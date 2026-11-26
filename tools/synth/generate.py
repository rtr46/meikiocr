# ./tools/synth/generate.py
"""
Synthetic benchmark/training data generator for meikiocr.

Renders Japanese text (horizontal dialog boxes and vertical columns) onto
game-like backgrounds and writes, for each sample, an image plus a ground-truth
JSON file with per-line and per-character boxes.

Usage:
    python tools/synth/generate.py --out bench/data/synth-v2 --count 400 --seed 0

Text comes from the corpora in tools/synth/corpus/ (built by build_corpus.py:
dialogue.txt from subtitles, words.txt from JMdict) mixed with the small
built-in corpus.txt; without them, corpus.txt alone is used. --corpus FILE[:W]
(repeatable) overrides the mix.

Fonts: the default Japanese system fonts, every font in the per-user font folder
(%LOCALAPPDATA%/Microsoft/Windows/Fonts) and tools/synth/fonts/ that has kana,
plus --font-dir/--font. A font is only given lines it can draw (per-character
coverage check), and variable fonts are drawn at random weights.

Text size is biased towards small text (in final image pixels: ~40% 10-16 px,
~35% 16-24 px, ~25% 24-48 px), since small text is what OCR finds hardest.

Ground truth schema (one JSON per image, same stem as the image):
    {
      "image": "000000.png",
      "width": 1280, "height": 720,
      "lines": [                         # in reading order
        {"text": "...", "is_vertical": false,
         "size": 14,                     # font size in image pixels
         "bbox": [x1, y1, x2, y2],       # union of the line's char boxes
         "chars": [{"char": "あ", "bbox": [x1, y1, x2, y2]}, ...]}
      ]
    }

Whitespace is rendered (as spacing) but never appears in "text" or "chars",
because the recognizer never outputs it either.

Generation is deterministic for a given --seed, corpora, font set and Pillow version.
"""

import argparse
import json
import os
import random
import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageFilter, ImageFont

HERE = Path(__file__).resolve().parent
CORPUS_DIR = HERE / "corpus"

DEFAULT_FONT_CANDIDATES = [
    # Windows
    "C:/Windows/Fonts/msgothic.ttc",
    "C:/Windows/Fonts/msmincho.ttc",
    "C:/Windows/Fonts/meiryo.ttc",
    "C:/Windows/Fonts/YuGothM.ttc",
    "C:/Windows/Fonts/BIZ-UDGothicR.ttc",
    "C:/Windows/Fonts/BIZ-UDMinchoM.ttc",
    # Linux (fonts-noto-cjk)
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/opentype/noto/NotoSerifCJK-Regular.ttc",
    # macOS
    "/System/Library/Fonts/ヒラギノ角ゴシック W3.ttc",
    "/System/Library/Fonts/ヒラギノ明朝 ProN.ttc",
]
FONT_DIRS = [
    Path(os.environ.get("LOCALAPPDATA", "")) / "Microsoft" / "Windows" / "Fonts" if os.environ.get("LOCALAPPDATA") else None,
    HERE / "fonts",
]
FONT_EXTS = {".ttf", ".otf", ".ttc"}
KANA_PROBE = "あいうえおかきくけこさしすせそアイウエオカキクケコ"

# Characters that need rotated/vertical glyph forms in vertical text. Pillow
# can't apply the OpenType 'vert' feature without libraqm, so vertical lines
# simply drop them.
VERTICAL_UNSUPPORTED = set("ー「」『』（）()…～〜―-")
# Punctuation that sits in the top-right of its cell in vertical text.
VERTICAL_TOP_RIGHT = set("、。")

IMAGE_SIZES = [(1280, 720), (960, 544), (1920, 1080), (1920, 1080), (2560, 1440), (800, 600), (1024, 768)]
# (weight, min px, max px) of the final text size
SIZE_BANDS = [(0.40, 10, 16), (0.35, 16, 24), (0.25, 24, 48)]


# --- corpora -------------------------------------------------------------------

def load_corpus(path):
    with open(path, encoding="utf-8") as f:
        return [line.strip() for line in f if line.strip()]


class Corpus:
    """Weighted mix of line lists."""

    def __init__(self, parts):
        self.parts = [(lines, w) for lines, w in parts if lines]
        self.total = sum(w for _, w in self.parts)

    @classmethod
    def default(cls):
        parts = [(load_corpus(HERE / "corpus.txt"), 0.1)]
        for name, w in (("dialogue.txt", 0.7), ("words.txt", 0.2)):
            if (CORPUS_DIR / name).exists():
                parts.append((load_corpus(CORPUS_DIR / name), w))
        return cls(parts)

    @classmethod
    def from_specs(cls, specs):
        parts = []
        for spec in specs:
            path, _, w = spec.rpartition(":") if spec.rpartition(":")[2].replace(".", "").isdigit() else (spec, "", "1")
            parts.append((load_corpus(path), float(w)))
        return cls(parts)

    def sample(self, rng, accept, tries=200):
        """A random line for which accept(line) is true, or None."""
        for _ in range(tries):
            r = rng.random() * self.total
            for lines, w in self.parts:
                r -= w
                if r <= 0:
                    break
            line = rng.choice(lines)
            if accept(line):
                return line
        return None


def as_corpus(corpus):
    return corpus if isinstance(corpus, Corpus) else Corpus([(corpus, 1.0)])


# --- fonts ---------------------------------------------------------------------

class FontInfo:
    """A font file, which characters it can draw, and its weight axis if it is variable."""

    _cache = {}

    def __init__(self, path):
        self.path = str(path)
        self.name = os.path.basename(self.path)
        self._has = {}
        probe = ImageFont.truetype(self.path, 32)
        self._notdef = self._mask(probe, "\U0010fffd")
        self._probe = probe
        try:
            axes = probe.get_variation_axes()
            wght = [a for a in axes if a.get("name") in (b"Weight", "Weight") or a.get("minimum", 0) >= 100]
            self.weights = (wght[0]["minimum"], wght[0]["maximum"]) if wght else None
        except (OSError, AttributeError):
            self.weights = None

    @classmethod
    def get(cls, path):
        if path not in cls._cache:
            cls._cache[path] = FontInfo(path)
        return cls._cache[path]

    @staticmethod
    def _mask(font, ch):
        im = Image.new("L", (64, 64))
        ImageDraw.Draw(im).text((16, 8), ch, font=font, fill=255)
        return im.tobytes()

    def has(self, ch):
        if ch.isspace():
            return True
        if ch not in self._has:
            m = self._mask(self._probe, ch)
            self._has[ch] = m != self._notdef and any(m)
        return self._has[ch]

    def covers(self, text):
        return all(self.has(ch) for ch in text)

    def load(self, size, rng):
        font = ImageFont.truetype(self.path, size)
        weight = None
        if self.weights:
            weight = rng.randint(int(self.weights[0]), int(self.weights[1]))
            font.set_variation_by_axes([weight])
        font.weight = weight  # part of the ink cache key
        return font, weight


def font_files(dirs):
    out = []
    for d in dirs:
        if d and Path(d).is_dir():
            out += sorted(str(p) for p in Path(d).iterdir() if p.suffix.lower() in FONT_EXTS)
    return out


def find_fonts(explicit=None, extra_dirs=()):
    """Font paths to use: explicit ones, else system defaults plus fonts in the font folders that have kana."""
    if explicit:
        fonts = [f for f in explicit if os.path.exists(f)]
        missing = [f for f in explicit if not os.path.exists(f)]
        if missing:
            print(f"warning: fonts not found: {missing}", file=sys.stderr)
    else:
        fonts = [f for f in DEFAULT_FONT_CANDIDATES if os.path.exists(f)]
        for path in font_files([*FONT_DIRS, *extra_dirs]):
            try:
                if FontInfo.get(path).covers(KANA_PROBE):
                    fonts.append(path)
            except OSError:
                pass
    if not fonts:
        sys.exit("error: no Japanese fonts found; pass --font PATH (e.g. Noto Sans JP)")
    return fonts


# --- backgrounds -------------------------------------------------------------

def random_color(rng, dark):
    lo, hi = (0, 90) if dark else (165, 255)
    return tuple(rng.randint(lo, hi) for _ in range(3))


def make_background(rng, w, h):
    kind = rng.choice(["solid", "gradient", "noise", "blocks"])
    dark = rng.random() < 0.5
    if kind == "solid":
        return Image.new("RGB", (w, h), random_color(rng, dark))
    if kind == "gradient":
        c1, c2 = random_color(rng, dark), random_color(rng, rng.random() < 0.5)
        grad = Image.linear_gradient("L").resize((w, h))
        if rng.random() < 0.5:
            grad = grad.rotate(90, expand=False).resize((w, h))
        return Image.composite(Image.new("RGB", (w, h), c2), Image.new("RGB", (w, h), c1), grad)
    if kind == "noise":
        small = Image.effect_noise((max(1, w // 16), max(1, h // 16)), 60).convert("RGB")
        return small.resize((w, h), Image.BILINEAR)
    # blocks: crude "scenery" of overlapping rectangles
    img = Image.new("RGB", (w, h), random_color(rng, dark))
    d = ImageDraw.Draw(img)
    for _ in range(rng.randint(3, 10)):
        x1, y1 = rng.randint(0, w), rng.randint(0, h)
        d.rectangle([x1, y1, x1 + rng.randint(50, w // 2), y1 + rng.randint(50, h // 2)],
                    fill=random_color(rng, rng.random() < 0.5))
    return img


def luminance(c):
    return 0.299 * c[0] + 0.587 * c[1] + 0.114 * c[2]


def draw_panel(rng, img, box, size):
    """A game text box behind `box`: solid, semi-transparent, gradient or rounded; returns its mean colour."""
    x1, y1, x2, y2 = [int(v) for v in box]
    style = rng.choice(["solid", "translucent", "gradient", "rounded"])
    color = random_color(rng, dark=rng.random() < 0.7)
    overlay = Image.new("RGBA", img.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(overlay)
    alpha = rng.randint(130, 220) if style == "translucent" else 255
    outline = random_color(rng, rng.random() < 0.5) + (255,) if rng.random() < 0.5 else None
    width = max(1, size // 10)
    if style == "gradient":
        other = random_color(rng, dark=luminance(color) < 128)
        for y in range(y1, y2 + 1):
            t = (y - y1) / max(1, y2 - y1) * 0.5
            c = tuple(int(a + (b - a) * t) for a, b in zip(color, other))
            d.line([(x1, y), (x2, y)], fill=c + (255,))
        if outline:
            d.rectangle([x1, y1, x2, y2], outline=outline, width=width)
    elif style == "rounded":
        d.rounded_rectangle([x1, y1, x2, y2], radius=max(4, size // 2), fill=color + (alpha,), outline=outline,
                            width=width)
    else:
        d.rectangle([x1, y1, x2, y2], fill=color + (alpha,), outline=outline, width=width)
    img.paste(Image.alpha_composite(img.convert("RGBA"), overlay).convert("RGB"))
    return img.crop((max(0, x1), max(0, y1), min(img.width, x2 + 1), min(img.height, y2 + 1))).resize((1, 1)).getpixel((0, 0))


# --- text layout -------------------------------------------------------------

_INK_CACHE = {}


def ink_bbox(font, ch):
    """Tight ink bbox of `ch` relative to the draw origin (Pillow's getbbox
    reports the advance width horizontally, not the ink)."""
    key = (font.path, font.size, getattr(font, "weight", None), ch)
    if key not in _INK_CACHE:
        pad = font.size
        canvas = Image.new("L", (font.size * 3, font.size * 3), 0)
        ImageDraw.Draw(canvas).text((pad, pad), ch, font=font, fill=255)
        bb = canvas.getbbox()
        _INK_CACHE[key] = None if bb is None else (bb[0] - pad, bb[1] - pad, bb[2] - pad, bb[3] - pad)
    return _INK_CACHE[key]


def layout_horizontal(font, text, x, y):
    """Returns [(char, ink_bbox, draw_xy)] for one horizontal line starting at (x, y)."""
    out = []
    cx = x
    for ch in text:
        adv = font.getlength(ch)
        bb = None if ch.isspace() else ink_bbox(font, ch)
        if bb is not None:
            bx1, by1, bx2, by2 = bb
            out.append((ch, [cx + bx1, y + by1, cx + bx2, y + by2], (cx, y)))
        cx += adv
    return out, cx - x


def layout_vertical(font, size, text, x, y, spacing):
    """Returns [(char, ink_bbox, draw_xy)] for one vertical column whose cell starts at (x, y)."""
    out = []
    cy = y
    step = size + spacing
    for ch in text:
        bb = None if ch.isspace() else ink_bbox(font, ch)
        if bb is not None:
            bx1, by1, bx2, by2 = bb
            cw, ch_h = bx2 - bx1, by2 - by1
            if ch in VERTICAL_TOP_RIGHT:
                # move the glyph's ink into the top-right of the cell
                dx = x + size * 0.85 - bx2
                dy = cy + size * 0.15 - by1
            else:
                # centre the ink in the size x size cell
                dx = x + (size - cw) / 2 - bx1
                dy = cy + (size - ch_h) / 2 - by1
            out.append((ch, [dx + bx1, dy + by1, dx + bx2, dy + by2], (dx, dy)))
        cy += step
    return out, cy - y


def union(boxes):
    return [min(b[0] for b in boxes), min(b[1] for b in boxes),
            max(b[2] for b in boxes), max(b[3] for b in boxes)]


def pick_size(rng):
    r = rng.random()
    for w, lo, hi in SIZE_BANDS:
        r -= w
        if r <= 0:
            return rng.randint(lo, hi)
    return rng.randint(SIZE_BANDS[-1][1], SIZE_BANDS[-1][2])


# --- sample ------------------------------------------------------------------

def make_sample(rng, corpus, fonts, vertical_ratio):
    corpus = as_corpus(corpus)
    W, H = rng.choice(IMAGE_SIZES)
    target = pick_size(rng)  # final text size in image pixels
    # "pixel" style: render small, upscale with nearest neighbour at the end (only where the result stays legible)
    pixel_scale = rng.choice([2, 3]) if rng.random() < 0.15 and target >= 16 else 1
    w, h = W // pixel_scale, H // pixel_scale
    size = max(8, round(target / pixel_scale))

    img = make_background(rng, w, h)
    info = FontInfo.get(rng.choice(fonts))
    is_vertical = rng.random() < vertical_ratio

    def accept(line):
        if is_vertical:
            line = "".join(c for c in line if c not in VERTICAL_UNSUPPORTED)
        return len(line.strip()) >= 1 and info.covers(line)

    def take():
        t = corpus.sample(rng, accept)
        if t is None:
            return None
        return "".join(c for c in t if c not in VERTICAL_UNSUPPORTED) if is_vertical else t

    texts = [t for t in (take() for _ in range(rng.randint(1, 4))) if t and t.strip()]
    if not texts:  # nothing this font can draw came up: start over
        return make_sample(rng, corpus, fonts, vertical_ratio)

    if is_vertical:
        longest = max((len(t) for t in texts), default=1)
        spacing_frac = rng.uniform(0.0, 0.15)
        size = max(8, min(size, int((h * 0.9) / (longest * (1 + spacing_frac)))))
        spacing = int(size * spacing_frac)
        col_gap = int(size * rng.uniform(0.3, 0.9))
        block_w = len(texts) * size + (len(texts) - 1) * col_gap
        block_h = longest * (size + spacing)
        x0 = rng.randint(4, max(5, w - block_w - 4))
        y0 = rng.randint(4, max(5, h - block_h - 4))
        font, weight = info.load(size, rng)
    else:
        font, weight = info.load(size, rng)
        longest_px = max((font.getlength(t) for t in texts), default=1)
        if longest_px > w * 0.92:
            size = max(8, int(size * (w * 0.92) / longest_px))
            font, weight = info.load(size, rng)
        line_gap = int(size * rng.uniform(0.3, 0.9))
        block_w = int(max((font.getlength(t) for t in texts), default=1))
        block_h = len(texts) * size + (len(texts) - 1) * line_gap
        x0 = rng.randint(4, max(5, w - block_w - 4))
        y0 = rng.randint(4, max(5, h - block_h - 4)) if rng.random() < 0.5 else max(4, h - block_h - rng.randint(8, max(9, h // 8)))

    # text box panel (most game text sits on one); its colour drives text contrast
    panel = rng.random() < 0.85
    if panel:
        pad = int(size * rng.uniform(0.4, 1.2))
        bg = draw_panel(rng, img, [x0 - pad, y0 - pad, x0 + block_w + pad, y0 + block_h + pad], size)
    else:
        bg = img.getpixel((min(w - 1, x0 + 1), min(h - 1, y0 + 1)))
    draw = ImageDraw.Draw(img)

    text_color = random_color(rng, dark=luminance(bg) > 128)
    stroke = rng.choice([0, 0, 0, 1, 2]) if pixel_scale == 1 and size >= 14 else rng.choice([0, 0, 0, 1])
    stroke_color = random_color(rng, dark=luminance(text_color) > 128)
    shadow = rng.random() < 0.2

    lines = []
    if is_vertical:
        # columns are read right-to-left
        for ci, t in enumerate(texts):
            cx = x0 + block_w - size - ci * (size + col_gap)
            placed, _ = layout_vertical(font, size, t, cx, y0, spacing)
            if placed:
                lines.append(placed)
    else:
        for li, t in enumerate(texts):
            placed, _ = layout_horizontal(font, t, x0, y0 + li * (size + line_gap))
            if placed:
                lines.append(placed)

    for placed in lines:
        for ch, _, (dx, dy) in placed:
            if shadow:
                off = max(1, size // 12)
                draw.text((dx + off, dy + off), ch, font=font, fill=(0, 0, 0))
            draw.text((dx, dy), ch, font=font, fill=text_color, stroke_width=stroke, stroke_fill=stroke_color)

    if pixel_scale > 1:
        img = img.resize((w * pixel_scale, h * pixel_scale), Image.NEAREST)
    if rng.random() < 0.15:
        img = img.filter(ImageFilter.GaussianBlur(rng.uniform(0.3, 0.8)))

    out_lines = []
    for placed in lines:
        chars = []
        for ch, b, _ in placed:
            pad = stroke
            bb = [b[0] - pad, b[1] - pad, b[2] + pad, b[3] + pad]
            bb = [int(round(v * pixel_scale)) for v in bb]
            bb = [max(0, min(bb[0], img.width)), max(0, min(bb[1], img.height)),
                  max(0, min(bb[2], img.width)), max(0, min(bb[3], img.height))]
            chars.append({"char": ch, "bbox": bb})
        out_lines.append({
            "text": "".join(c["char"] for c in chars),
            "is_vertical": is_vertical,
            "size": size * pixel_scale,
            "bbox": union([c["bbox"] for c in chars]),
            "chars": chars,
        })

    meta = {"font": info.name, "font_size": size * pixel_scale, "weight": weight,
            "pixel_scale": pixel_scale, "stroke": stroke, "shadow": shadow, "panel": panel}
    return img, out_lines, meta


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True, help="Output directory")
    ap.add_argument("--count", type=int, default=200)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--vertical-ratio", type=float, default=0.35)
    ap.add_argument("--corpus", action="append", help="FILE or FILE:WEIGHT (repeatable). Default: see above.")
    ap.add_argument("--font", action="append", help="Font file (repeatable); only these fonts are used.")
    ap.add_argument("--font-dir", action="append", default=[], help="Extra folder of fonts (repeatable)")
    ap.add_argument("--jpeg", action="store_true", help="Save as JPEG (random quality 60-95) instead of PNG")
    args = ap.parse_args()

    rng = random.Random(args.seed)
    corpus = Corpus.from_specs(args.corpus) if args.corpus else Corpus.default()
    fonts = find_fonts(args.font, args.font_dir)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    for i in range(args.count):
        img, lines, meta = make_sample(rng, corpus, fonts, args.vertical_ratio)
        stem = f"{i:06d}"
        if args.jpeg:
            name = stem + ".jpg"
            img.save(out / name, quality=rng.randint(60, 95))
        else:
            name = stem + ".png"
            img.save(out / name)
        gt = {"image": name, "width": img.width, "height": img.height, "lines": lines, "meta": meta}
        with open(out / f"{stem}.json", "w", encoding="utf-8") as f:
            json.dump(gt, f, ensure_ascii=False, indent=1)

    names = ", ".join(sorted(FontInfo.get(f).name for f in fonts))
    print(f"wrote {args.count} samples to {out} using {len(fonts)} font(s): {names}")


if __name__ == "__main__":
    main()
