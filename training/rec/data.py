# ./training/rec/data.py
"""Training data for the character recognizers: single text lines rendered on the fly and cut
exactly as the pipeline cuts them.

A sample is one recognizer input (horizontal: [3, 32, 960]; vertical: [3, 480, 32]), BGR in [0, 1]
and zero-padded like meikiocr's, built from:
  1. a block of 1-4 lines (or columns) of corpus text drawn with tools/synth's fonts, panels and
     effects, at 9-48 px. Vertical text gets the glyph forms Pillow can't draw without libraqm
     (ー「」…～ rotated 90 degrees, small kana and 、。 in the top-right of their cell);
  2. one line of it, boxed the way a detector would box it: the ink box grown or shrunk by a random
     fraction of the thickness on each side, so neighbours can intrude and edges can clip;
  3. the pipeline's own cutting: _plan_horizontal_segments / _plan_vertical_segments pick the
     pieces, one is chosen, resized with _crop_interpolation and padded to the model size.

Targets are per character, in "sequence" coordinates: u along the reading direction and v across
it, in model-input pixels. A character counts when at least 60% of its length is inside the piece;
one cut more than that is ignored in the loss rather than labeled either way.

Text is drawn from the synth corpora, keeping only lines the teacher's vocabulary covers (through
vocab_class, so full-width ？！１Ａ count as the ASCII classes the teacher has), and never a line that
appears in any benchmark set (bench/data/*/*.json). A `random_ratio` of lines are instead random strings
of kana and kanji from the vocabulary, so rare characters get practice too. With `pseudo`, some lines come from real
screenshots instead: teacher-labeled lines whose text is trusted (training/pseudo_label.py, "text_ok"),
boxed and cut the same way.
"""

import json
import math
import random
import sys
import unicodedata
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFilter

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools" / "synth"))
sys.path.insert(0, str(ROOT))

import generate as G  # noqa: E402
from meikiocr.ocr import (INPUT_REC_HEIGHT, INPUT_REC_WIDTH, INPUT_VREC_HEIGHT, INPUT_VREC_WIDTH,  # noqa: E402
                          _crop_interpolation, _plan_horizontal_segments, _plan_vertical_segments)

# (weight, min px, max px) of the text size on screen
SIZE_BANDS = [(0.35, 9, 12), (0.25, 13, 16), (0.2, 17, 24), (0.2, 25, 48)]
# vertical forms drawn as the horizontal glyph rotated 90 degrees clockwise
ROTATE_IN_VERTICAL = set("ー「」『』（）()…～〜―-－‥＜＞〈〉《》【】［］｛｝[]{}=＝")
# small characters that sit in the top-right of their cell in vertical text
TOP_RIGHT_IN_VERTICAL = set("、。，．ぁぃぅぇぉっゃゅょゎァィゥェォッャュョヮヵヶ")
KEEP = 0.6      # a character this much inside a piece is a target
IGNORE = 0.25   # one between IGNORE and KEEP inside is masked out of the loss


def pick_band(rng, bands=SIZE_BANDS):
    r = rng.random()
    for w, lo, hi in bands:
        r -= w
        if r <= 0:
            return rng.randint(lo, hi)
    return rng.randint(bands[-1][1], bands[-1][2])


def benchmark_texts(data_root=ROOT / "bench" / "data"):
    """Every ground-truth line in the benchmark sets, whitespace removed (kept out of training)."""
    out = set()
    for js in Path(data_root).glob("*/*.json"):
        try:
            gt = json.loads(js.read_text(encoding="utf-8"))
        except (ValueError, UnicodeDecodeError):
            continue
        if not isinstance(gt, dict):  # not a label file (e.g. a scan list kept beside a frame pool)
            continue
        for line in gt.get("lines", []):
            out.add("".join(line.get("text", "").split()))
    return out


def _strip(text):
    return "".join(text.split())


def vocab_class(vocab, ch):
    """The class index of character `ch`, or None: its own code point's, or else its NFKC form's. The
    teacher's vocabulary has ？！１Ａ：（） only as their ASCII forms (and outputs those for them); without
    this, every corpus line containing one (21% of them) was left out of training."""
    c = vocab.get(ord(ch))
    if c is None:
        n = unicodedata.normalize("NFKC", ch)
        if len(n) == 1:
            c = vocab.get(ord(n))
    return c


class LineSampler:
    """Renders recognizer inputs and their character targets. `vocab` maps code point -> class index."""

    def __init__(self, vertical, vocab, corpus=None, fonts=None, exclude=None, seed=0, max_chars=None,
                 pseudo=(), pseudo_ratio=0.0, random_ratio=0.1, latin_ratio=0.0, pseudo_max_repeats=0,
                 pseudo_hard_weight=1.0, cite_ratio=0.0):
        """`pseudo`: records from training/pseudo_label.load_pseudo; their lines of this orientation (with
        every character in the vocabulary) are used a `pseudo_ratio` of the time instead of rendered ones.
        With pseudo_max_repeats, at most that many lines with the same text are kept (dialogue stays on screen
        over several frames). A line the student misread when it was labelled ("agrees": false, from
        pseudo_label.py --teacher-text) is drawn pseudo_hard_weight times as often. A pseudo line is never used
        when its text (NFKC, no spaces) is a line of any benchmark set (4+ characters), or, at 8+ characters, is part
        of one or contains one, like the corpus lines: so a frame pool from a test game's video (its other frames)
        can't teach the test lines themselves, nor the half-typed copies a typewriter text effect leaves in the
        frames before them.
        `latin_ratio` of horizontal lines are Latin-script text (tools/synth/latin.py): English, URLs,
        commands, numbers, product names inside Japanese.
        `cite_ratio` of horizontal rendered lines get 1-2 Wikipedia-style citation marks ("[58]", "[要出典]",
        "[注釈 3]"): smaller, raised to the top of the line, usually link blue. At 0 nothing changes, not even the
        random draws, so earlier runs render the same lines."""
        self.vertical = vertical
        self.exclude = benchmark_texts() if exclude is None else exclude
        held_out = {t for t in (unicodedata.normalize("NFKC", e) for e in self.exclude) if len(t) >= 4}
        held_long = "\0".join(t for t in held_out if len(t) >= 8)
        held_long_set = {t for t in held_out if len(t) >= 8}

        def is_held_out(text):
            t = "".join(unicodedata.normalize("NFKC", text).split())
            if t in held_out:
                return True
            if len(t) < 8:
                return False
            return t in held_long or any(t[i:j] in held_long_set for i in range(len(t) - 7)
                                         for j in range(i + 8, len(t) + 1))

        self.pseudo_lines, weights, seen = [], [], {}
        for rec in pseudo:
            for l in rec["lines"]:
                if (l["is_vertical"] != vertical or not l["chars"] or not l.get("text_ok", True)
                        or any(vocab_class(vocab, c["char"]) is None for c in l["chars"])):
                    continue
                text = "".join(c["char"] for c in l["chars"])
                if is_held_out(text):
                    continue
                seen[text] = seen.get(text, 0) + 1
                if pseudo_max_repeats and seen[text] > pseudo_max_repeats:
                    continue
                self.pseudo_lines.append((rec["image_path"], [(c["char"], c["bbox"]) for c in l["chars"]],
                                          int(min(l["bbox"][2] - l["bbox"][0], l["bbox"][3] - l["bbox"][1]))))
                weights.append(pseudo_hard_weight if l.get("agrees") is False else 1.0)
        # cumulative weights for a weighted draw; None keeps the plain draw (and earlier runs' sequences)
        self._pseudo_cum = None
        if any(w != 1.0 for w in weights):
            total, self._pseudo_cum = 0.0, []
            for w in weights:
                total += w
                self._pseudo_cum.append(total)
        self.pseudo_ratio = pseudo_ratio if self.pseudo_lines else 0.0
        self._image_cache = (None, None)
        self.vocab = vocab
        self.corpus = corpus if corpus is not None else G.Corpus.default()
        self.fonts = fonts if fonts is not None else G.find_fonts()
        self.rng = random.Random(seed)
        self.max_chars = max_chars or (24 if vertical else 48)
        self.length = INPUT_VREC_HEIGHT if vertical else INPUT_REC_WIDTH
        self.random_ratio = random_ratio
        self.latin_ratio = 0.0 if vertical else latin_ratio
        self.cite_ratio = 0.0 if vertical else cite_ratio
        # kana and kanji, each as likely as the next: rare characters get as much practice as common ones
        self.random_pool = [chr(c) for c in vocab if 0x3041 <= c <= 0x30FA or 0x4E00 <= c <= 0x9FFF]

    # --- text -------------------------------------------------------------------------------------

    def _ok(self, text, info):
        s = _strip(text)
        if not s or s in self.exclude or not info.covers(s):
            return False
        return all(vocab_class(self.vocab, c) is not None for c in s)

    def _text(self, info, n_max):
        """A corpus line (or a random part of one) the font and the vocabulary cover."""
        rng = self.rng
        if rng.random() < 0.08:
            from screens import ui_string
            for _ in range(10):
                t = ui_string(rng)
                if self._ok(t, info):
                    return t
        if self.latin_ratio and rng.random() < self.latin_ratio:
            from latin import latin_text
            for _ in range(10):
                ja = self.corpus.sample(rng, lambda line: self._ok(line, info)) if rng.random() < 0.5 else None
                t = latin_text(rng, ja[: rng.randint(1, 20)] if ja else None)[:n_max].strip()
                if self._ok(t, info):
                    return t
        if self.random_pool and rng.random() < self.random_ratio:
            for _ in range(10):
                t = "".join(rng.choice(self.random_pool) for _ in range(rng.randint(1, min(n_max, 16))))
                if self._ok(t, info):
                    return t
        t = self.corpus.sample(rng, lambda line: self._ok(line, info))
        if t is None:
            return None
        if not self.vertical and n_max > 30 and rng.random() < 0.5:  # long dialogue lines: join a few
            for _ in range(rng.randint(1, 3)):
                more = self.corpus.sample(rng, lambda line: self._ok(line, info))
                if more:
                    t += rng.choice(["", "　", "、"]) + more
        if len(t) > n_max or rng.random() < 0.3:
            n = rng.randint(1, min(len(t), n_max))
            start = rng.randint(0, len(t) - n)
            t = t[start:start + n]
            if not _strip(t):
                return None
        return t

    # --- drawing ----------------------------------------------------------------------------------

    def _draw_char(self, img, draw, font, ch, xy, fill, stroke, stroke_fill, shadow, rotate):
        if not rotate:
            if shadow:
                off = max(1, font.size // 12)
                draw.text((xy[0] + off, xy[1] + off), ch, font=font, fill=(0, 0, 0))
            draw.text(xy, ch, font=font, fill=fill, stroke_width=stroke, stroke_fill=stroke_fill)
            return
        s = font.size * 3
        tmp = Image.new("RGBA", (s, s), (0, 0, 0, 0))
        ImageDraw.Draw(tmp).text((font.size, font.size), ch, font=font, fill=fill + (255,),
                                 stroke_width=stroke, stroke_fill=stroke_fill + (255,))
        tmp = tmp.transpose(Image.Transpose.ROTATE_270)
        img.paste(tmp, (int(round(xy[0])), int(round(xy[1]))), tmp)

    def _layout_vertical(self, font, size, text, x, y, spacing):
        """Like generate.layout_vertical, plus rotated forms and top-right small kana. Returns
        [(char, ink box, draw xy, rotate)] for the non-space characters."""
        out, cy, step = [], y, size + spacing
        for ch in text:
            if ch.isspace():
                cy += step
                continue
            rotate = ch in ROTATE_IN_VERTICAL
            bb = G.ink_bbox(font, ch)
            if bb is None:
                cy += step
                continue
            bx1, by1, bx2, by2 = bb
            if rotate:
                # glyph drawn at (size, size) in a 3*size canvas, rotated clockwise: ink (x, y) -> (3s-1-y, x)
                s3 = font.size * 3
                rx1, ry1 = s3 - (font.size + by2), font.size + bx1
                rx2, ry2 = s3 - (font.size + by1), font.size + bx2
                cw, chh = rx2 - rx1, ry2 - ry1
                ox = x + (size - cw) / 2 - rx1
                oy = cy + (size - chh) / 2 - ry1
                out.append((ch, [ox + rx1, oy + ry1, ox + rx2, oy + ry2], (ox, oy), True))
            else:
                cw, chh = bx2 - bx1, by2 - by1
                if ch in TOP_RIGHT_IN_VERTICAL:
                    dx = x + size * 0.9 - bx2
                    dy = cy + size * 0.1 - by1
                else:
                    dx = x + (size - cw) / 2 - bx1
                    dy = cy + (size - chh) / 2 - by1
                out.append((ch, [dx + bx1, dy + by1, dx + bx2, dy + by2], (dx, dy), False))
            cy += step
        return out

    def _citation(self):
        """A citation mark's text, as Japanese Wikipedia prints them."""
        rng = self.rng
        r = rng.random()
        if r < 0.75:
            return f"[{rng.choice([rng.randint(1, 9), rng.randint(10, 99), rng.randint(100, 250)])}]"
        if r < 0.85:
            return "[要出典]"
        if r < 0.95:
            return f"[注釈{rng.randint(1, 12)}]"
        return "".join(f"[{rng.randint(1, 60)}]" for _ in range(rng.randint(2, 3)))

    def _layout_with_citations(self, font, size, text, x, y):
        """layout_horizontal, plus (at cite_ratio) citation marks after random characters: drawn at 0.55-0.7 of
        the size with their tops near the line's top. Returns [(char, ink box, draw xy, rotate, font, fill)] where
        font/fill are None for the line's own."""
        rng = self.rng
        if not self.cite_ratio or rng.random() >= self.cite_ratio or len(text) < 2:
            p, _ = G.layout_horizontal(font, text, x, y)
            return [(c, b, xy, False, None, None) for c, b, xy in p]
        small = font.font_variant(size=max(6, round(size * rng.uniform(0.55, 0.7))))
        cuts = sorted(rng.sample(range(1, len(text) + 1), min(len(text), rng.choice([1, 1, 2]))))
        blue = "link" if rng.random() < 0.7 else None  # link blue, picked against the background when drawn
        out, cx, prev = [], x, 0
        for cut in cuts + [None]:
            seg = text[prev:cut] if cut is not None else text[prev:]
            p, adv = G.layout_horizontal(font, seg, cx, y)
            out += [(c, b, xy, False, None, None) for c, b, xy in p]
            cx += adv
            if cut is None:
                break
            mark = self._citation()
            p, adv = G.layout_horizontal(small, mark, cx, y - size * rng.uniform(0.0, 0.12))
            out += [(c, b, xy, False, small, blue) for c, b, xy in p]
            cx += adv + size * 0.05
            prev = cut
        return out

    def _render_block(self):
        """Draws 1-4 lines; returns (BGR image, [[(char, ink box)] per line], size)."""
        rng = self.rng
        target = pick_band(rng)
        pixel_scale = rng.choice([2, 3]) if rng.random() < 0.1 and target >= 16 else 1
        size = max(8, round(target / pixel_scale)) if pixel_scale > 1 else target
        info = G.FontInfo.get(rng.choice(self.fonts))
        font, _ = info.load(size, rng)
        n_lines = rng.choice([1, 1, 2, 3, 4])
        # long enough to exercise splitting: vertical columns past 320 px scaled, horizontal past 40 heights
        n_max = rng.choice([8, 16, 30]) if self.vertical else rng.choice([12, 30, 60])
        texts = [t for t in (self._text(info, n_max) for _ in range(n_lines)) if t]
        if not texts:
            return None

        gap = int(size * rng.uniform(0.15, 0.9))
        margin = int(size * 2) + 8
        if self.vertical:
            spacing = int(size * rng.uniform(0.0, 0.2))
            placed = []
            for i, t in enumerate(texts):
                x = margin + (len(texts) - 1 - i) * (size + gap)
                placed.append(self._layout_vertical(font, size, t, x, margin, spacing))
            w = margin * 2 + len(texts) * size + (len(texts) - 1) * gap
            h = margin * 2 + max(len(t) for t in texts) * (size + spacing)
        else:
            placed = []
            for i, t in enumerate(texts):
                placed.append(self._layout_with_citations(font, size, t, margin, margin + i * (size + gap)))
            w = margin * 2 + int(max(font.getlength(t) for t in texts))
            if any(c[4] is not None for p in placed for c in p):
                # citation marks add width the plain text's advance doesn't count
                w = max(w, int(max(b[2] for p in placed for _, b, *_ in p)) + margin)
            h = margin * 2 + len(texts) * size + (len(texts) - 1) * gap
        placed = [p for p in placed if p]
        if not placed:
            return None
        w, h = max(w, 120), max(h, 120)

        img = G.make_background(rng, w, h)
        if rng.random() < 0.8:
            pad = int(size * rng.uniform(0.3, 1.0))
            bg = G.draw_panel(rng, img, [margin - pad, margin - pad, w - margin + pad, h - margin + pad], size)
        else:
            bg = img.getpixel((margin, margin))
        draw = ImageDraw.Draw(img)
        fill = G.random_color(rng, dark=G.luminance(bg) > 128)
        stroke = rng.choice([0, 0, 0, 1, 2]) if pixel_scale == 1 and size >= 14 else rng.choice([0, 0, 0, 1])
        stroke_fill = G.random_color(rng, dark=G.luminance(fill) > 128)
        shadow = rng.random() < 0.2
        for p in placed:
            for ch, _, xy, rotate, *own in p:
                f, c = own if own else (None, None)
                if c == "link":
                    c = (51, 102, 204) if G.luminance(bg) > 128 else (150, 185, 255)
                self._draw_char(img, draw, f or font, ch, xy, c or fill, stroke if f is None else 0, stroke_fill,
                                shadow, rotate)

        if pixel_scale > 1:
            img = img.resize((w * pixel_scale, h * pixel_scale), Image.NEAREST)
        if rng.random() < 0.15:
            img = img.filter(ImageFilter.GaussianBlur(rng.uniform(0.3, 0.9)))
        bgr = cv2.cvtColor(np.asarray(img), cv2.COLOR_RGB2BGR)
        if rng.random() < 0.25:
            ok, enc = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, rng.randint(35, 90)])
            bgr = cv2.imdecode(enc, cv2.IMREAD_COLOR)
        if rng.random() < 0.2:
            bgr = np.clip(bgr.astype(np.float32) + np.random.default_rng(rng.getrandbits(32)).normal(
                0, rng.uniform(2, 8), bgr.shape), 0, 255).astype(np.uint8)
        lines = [[(ch, [v * pixel_scale for v in b]) for ch, b, *_ in p] for p in placed]
        return bgr, lines, target

    def _pseudo_block(self):
        """A teacher-labeled line from a real screenshot, as (BGR image, [its chars], size)."""
        if self._pseudo_cum is None:
            path, chars, size = self.rng.choice(self.pseudo_lines)
        else:
            path, chars, size = self.rng.choices(self.pseudo_lines, cum_weights=self._pseudo_cum)[0]
        if self._image_cache[0] != path:
            data = np.fromfile(path, np.uint8)  # non-ASCII paths: cv2.imread can't open them on Windows
            self._image_cache = (path, cv2.imdecode(data, cv2.IMREAD_COLOR) if data.size else None)
        img = self._image_cache[1]
        return None if img is None else (img, [chars], size)

    # --- cutting like the pipeline ----------------------------------------------------------------

    def _detector_box(self, chars, img_w, img_h):
        """The line's ink box, each side moved by a random fraction of the thickness (outward mostly)."""
        rng = self.rng
        x1 = min(b[0] for _, b in chars); y1 = min(b[1] for _, b in chars)
        x2 = max(b[2] for _, b in chars); y2 = max(b[3] for _, b in chars)
        t = (x2 - x1) if self.vertical else (y2 - y1)
        across = lambda: rng.uniform(-0.08, 0.25) * t
        along = lambda: rng.uniform(-0.05, 0.4) * t
        if self.vertical:
            x1, x2, y1, y2 = x1 - across(), x2 + across(), y1 - along(), y2 + along()
        else:
            y1, y2, x1, x2 = y1 - across(), y2 + across(), x1 - along(), x2 + along()
        box = [int(round(max(0, x1))), int(round(max(0, y1))), int(round(min(img_w, x2))), int(round(min(img_h, y2)))]
        if box[2] - box[0] < 2 or box[3] - box[1] < 2:
            return None
        return box

    def _cut(self, img, box):
        """The pipeline's pieces of `box`; returns a random one as (tensor CHW, piece box, scale_u, scale_v,
        content length)."""
        x1, y1, x2, y2 = box
        if self.vertical:
            w = x2 - x1
            scale = INPUT_VREC_WIDTH / w
            starts, seg_h, max_h = _plan_vertical_segments(y1, y2, scale)
            sy1 = self.rng.choice(starts)
            py1, py2 = int(round(sy1)), min(int(round(sy1 + seg_h)), y2)
            crop = img[py1:py2, x1:x2]
            if crop.shape[0] <= 0:
                return None
            new_h = min(int(round(crop.shape[0] * scale)), max_h)
            if new_h < 1:
                return None
            resized = cv2.resize(crop, (INPUT_VREC_WIDTH, new_h), interpolation=_crop_interpolation(crop.shape[0], new_h))
            padded = np.pad(resized, ((0, INPUT_VREC_HEIGHT - new_h), (0, 0), (0, 0)))
            # u runs down (y), v across (x)
            return padded, (x1, py1, x2, py2), new_h / (py2 - py1), INPUT_VREC_WIDTH / w, new_h
        h = y2 - y1
        sx1, sx2 = self.rng.choice(_plan_horizontal_segments(x1, x2, h))
        piece = img[y1:y2, sx1:sx2]
        new_h = INPUT_REC_HEIGHT
        new_w = int(round((sx2 - sx1) * new_h / h))
        if new_w > INPUT_REC_WIDTH:
            new_h = int(round(new_h * INPUT_REC_WIDTH / new_w))
            new_w = INPUT_REC_WIDTH
        if new_w < 1 or new_h < 1:
            return None
        resized = cv2.resize(piece, (new_w, new_h), interpolation=_crop_interpolation(piece.shape[0], new_h))
        padded = np.pad(resized, ((0, INPUT_REC_HEIGHT - new_h), (0, INPUT_REC_WIDTH - new_w), (0, 0)))
        return padded, (sx1, y1, sx2, y2), new_w / (sx2 - sx1), new_h / h, new_w

    def sample(self):
        """(image float32 CHW BGR in [0,1], targets) where targets = {'chars': [(class, u1, u2, v1, v2)],
        'ignore': [(u1, u2)], 'text': str, 'size': px}; u along the reading direction in model pixels."""
        for _ in range(20):
            use_pseudo = self.pseudo_ratio and self.rng.random() < self.pseudo_ratio
            block = self._pseudo_block() if use_pseudo else self._render_block()
            if block is None:
                continue
            img, lines, size = block
            chars = self.rng.choice(lines)
            box = self._detector_box(chars, img.shape[1], img.shape[0])
            if box is None:
                continue
            cut = self._cut(img, box)
            if cut is None:
                continue
            tensor, (px1, py1, px2, py2), su, sv, content = cut
            targets, ignore, text = [], [], []
            for ch, (cx1, cy1, cx2, cy2) in chars:
                if self.vertical:
                    u1, u2, v1, v2 = (cy1 - py1) * su, (cy2 - py1) * su, (cx1 - px1) * sv, (cx2 - px1) * sv
                else:
                    u1, u2, v1, v2 = (cx1 - px1) * su, (cx2 - px1) * su, (cy1 - py1) * sv, (cy2 - py1) * sv
                length = max(1e-6, u2 - u1)
                inside = (min(u2, content) - max(u1, 0)) / length
                if inside >= KEEP:
                    targets.append((vocab_class(self.vocab, ch), max(0.0, u1), min(float(content), u2), v1, v2))
                    text.append(ch)
                elif inside > IGNORE:
                    ignore.append((max(0.0, u1), min(float(content), u2)))
            if not targets or len(targets) > self.max_chars:
                continue
            return (tensor.astype(np.float32) / 255.0).transpose(2, 0, 1), {
                "chars": targets, "ignore": ignore, "size": size, "text": "".join(text)}
        raise RuntimeError("could not render a sample in 20 tries")


def dense_targets(chars, ignore, length, stride, vertical_thickness=32):
    """Per-slot training targets for one sample (T = length / stride slots, slot k centred at (k+0.5)*stride):
        heat   [T]     gaussian peaks at character centres (CenterNet style), 1.0 at the centre slot
        cls    [T]     class index on each character's core slots (its middle half), -1 elsewhere
        reg    [T, 4]  (centre-u1, u2-centre, v1, v2) / thickness on the core slots
        mask   [T]     0 where the heat loss is ignored (characters cut at a piece edge)
    """
    T = length // stride
    heat = np.zeros(T, np.float32)
    cls = np.full(T, -1, np.int64)
    reg = np.zeros((T, 4), np.float32)
    mask = np.ones(T, np.float32)
    centres = (np.arange(T) + 0.5) * stride
    for u1, u2 in ignore:
        mask[max(0, int(u1 // stride)):min(T, int(math.ceil(u2 / stride)))] = 0
    for c, u1, u2, v1, v2 in chars:
        cu = (u1 + u2) / 2
        k = min(T - 1, max(0, int(cu // stride)))
        sigma = max(0.5, (u2 - u1) / stride / 6)
        g = np.exp(-((np.arange(T) - k) ** 2) / (2 * sigma ** 2)).astype(np.float32)
        heat = np.maximum(heat, g)
        heat[k] = 1.0
        q1, q2 = cu - (u2 - u1) / 4, cu + (u2 - u1) / 4
        core = [j for j in range(max(0, int(q1 // stride)), min(T, int(q2 // stride) + 1))] or [k]
        if k not in core:
            core.append(k)
        for j in core:
            cls[j] = c
            reg[j] = ((centres[j] - u1) / vertical_thickness, (u2 - centres[j]) / vertical_thickness,
                      v1 / vertical_thickness, v2 / vertical_thickness)
    return heat, cls, reg, mask


try:
    import torch

    class LineDataset(torch.utils.data.IterableDataset):
        """Endless samples; each DataLoader worker renders with its own seed."""

        def __init__(self, vertical, vocab, stride, seed, pseudo=(), pseudo_ratio=0.0, latin_ratio=0.0,
                     pseudo_max_repeats=0, pseudo_hard_weight=1.0, cite_ratio=0.0):
            self.vertical, self.vocab, self.stride, self.seed = vertical, vocab, stride, seed
            self.pseudo, self.pseudo_ratio, self.latin_ratio = pseudo, pseudo_ratio, latin_ratio
            self.pseudo_max_repeats, self.pseudo_hard_weight = pseudo_max_repeats, pseudo_hard_weight
            self.cite_ratio = cite_ratio

        def __iter__(self):
            info = torch.utils.data.get_worker_info()
            wid = info.id if info else 0
            sampler = LineSampler(self.vertical, self.vocab, seed=self.seed * 1000 + wid, pseudo=self.pseudo,
                                  pseudo_ratio=self.pseudo_ratio, latin_ratio=self.latin_ratio,
                                  pseudo_max_repeats=self.pseudo_max_repeats, pseudo_hard_weight=self.pseudo_hard_weight,
                                  cite_ratio=self.cite_ratio)
            length = INPUT_VREC_HEIGHT if self.vertical else INPUT_REC_WIDTH
            while True:
                img, t = sampler.sample()
                heat, cls, reg, mask = dense_targets(t["chars"], t["ignore"], length, self.stride)
                yield (torch.from_numpy(img), torch.from_numpy(heat), torch.from_numpy(cls),
                       torch.from_numpy(reg), torch.from_numpy(mask))
except ImportError:  # the data module is usable without torch (tests, previews)
    pass
