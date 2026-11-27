# ./tools/synth/screens.py
"""
Full synthetic game screens for training the text detector.

generate.make_sample draws one block of text per image (the benchmark format).
A detector also has to cope with whole screens: several blocks at different
sizes, menus with many short rows, labels without a panel, UI strings such as
"HP 120/200", and clutter that isn't text. make_screen composes those, reusing
generate.py's fonts, backgrounds, panels and layout; optionally on procedural
game-art backgrounds (art.py), with rows of UI icons and with game lettering for
titles and signs (game_ui.py). It never changes generate.make_sample, so the
benchmark sets regenerate identically.

    from screens import make_screen
    img, lines = make_screen(random.Random(1), Corpus.default(), find_fonts())
    # img: PIL RGB image; lines: [{"text", "is_vertical", "size", "bbox", "chars"}]

Run directly to write a few screens (with boxes drawn) for a visual check:

    python tools/synth/screens.py --out bench/data/screens-preview --count 8 --draw
"""

import argparse
import json
import math
import random
import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageFilter

sys.path.insert(0, str(Path(__file__).resolve().parent))

from generate import (  # noqa: E402
    IMAGE_SIZES, VERTICAL_UNSUPPORTED, Corpus, FontInfo, as_corpus, draw_panel, find_fonts, layout_horizontal,
    layout_vertical, luminance, make_background, random_color, union,
)

SCREEN_SIZES = IMAGE_SIZES + [(1600, 900), (1366, 768), (3840, 2160)]
# (weight, min px, max px): weighted towards the 9-12 px text the detector misses most
SCREEN_SIZE_BANDS = [(0.35, 9, 12), (0.25, 13, 16), (0.2, 17, 24), (0.2, 25, 48)]
BLOCK_KINDS = [("dialogue", 0.3), ("menu", 0.2), ("vertical", 0.2), ("label", 0.2), ("dense", 0.1)]


def pick(rng, weighted):
    r = rng.random() * sum(w for _, w in weighted)
    for item, w in weighted:
        r -= w
        if r <= 0:
            return item
    return weighted[-1][0]


def pick_screen_size(rng):
    lo, hi = pick(rng, [((lo, hi), w) for w, lo, hi in SCREEN_SIZE_BANDS])
    return rng.randint(lo, hi)


def ui_string(rng):
    """Latin/digit UI text that games show next to Japanese (stats, counters, keys)."""
    a, b = rng.randint(1, 999), rng.randint(1, 999)
    return rng.choice([f"HP {a}/{max(a, b)}", f"MP {a}", f"LV {rng.randint(1, 99)}", f"{a * 10}G",
                       f"x{rng.randint(1, 99)}", f"{rng.randint(0, 23):02d}:{rng.randint(0, 59):02d}",
                       f"No.{a:03d}", f"{a}%", "START", "OK", "Lv.%d" % rng.randint(1, 99)])


def draw_clutter(rng, img):
    """Non-text shapes: they should not be detected as text."""
    d = ImageDraw.Draw(img)
    w, h = img.size
    for _ in range(rng.randint(0, 25)):
        x, y = rng.randint(0, w), rng.randint(0, h)
        s = rng.randint(4, max(5, min(w, h) // 6))
        col = random_color(rng, rng.random() < 0.5)
        kind = rng.choice(["ellipse", "rect", "line", "poly", "bar", "dots"])
        if kind == "ellipse":
            d.ellipse([x, y, x + s, y + s * rng.uniform(0.5, 1.5)], fill=col if rng.random() < 0.6 else None,
                      outline=col, width=rng.randint(1, 3))
        elif kind == "rect":
            d.rectangle([x, y, x + s, y + rng.randint(2, s)], fill=col if rng.random() < 0.5 else None,
                        outline=col, width=rng.randint(1, 3))
        elif kind == "line":
            d.line([x, y, x + rng.randint(-s * 2, s * 2), y + rng.randint(-s, s)], fill=col, width=rng.randint(1, 4))
        elif kind == "poly":
            d.polygon([(x + rng.randint(-s, s), y + rng.randint(-s, s)) for _ in range(rng.randint(3, 6))], fill=col)
        elif kind == "bar":  # gauges (HP bars) are long thin boxes, much like a text line
            bw, bh = rng.randint(40, max(41, w // 5)), rng.randint(3, 14)
            d.rectangle([x, y, x + bw, y + bh], outline=col, width=1)
            d.rectangle([x + 1, y + 1, x + 1 + int(bw * rng.random()), y + bh - 1], fill=random_color(rng, False))
        else:
            for k in range(rng.randint(3, 12)):
                r = rng.randint(1, 4)
                d.ellipse([x + k * r * 3, y, x + k * r * 3 + r * 2, y + r * 2], fill=col)


def _texts(rng, corpus, info, vertical, n, max_len=None, short=False):
    def accept(line):
        if vertical:
            line = "".join(c for c in line if c not in VERTICAL_UNSUPPORTED)
        line = line.strip()
        return 1 <= len(line) and (not short or len(line) <= 8) and info.covers(line)

    out = []
    for _ in range(n):
        if not vertical and rng.random() < 0.08 and info.covers("HP0123456789/:%.GxLVMNoSTARK"):
            out.append(ui_string(rng))
            continue
        t = corpus.sample(rng, accept)
        if t is None:
            continue
        if vertical:
            t = "".join(c for c in t if c not in VERTICAL_UNSUPPORTED)
        t = t.strip()
        if max_len:
            t = t[:max_len]
        if t:
            out.append(t)
    return out


# Separate items that games and apps set on one row: buttons, a speaker's name beside the line, menu entries
ROW_ITEMS = ["AUTO", "SKIP", "LOG", "SAVE", "LOAD", "Q.SAVE", "Q.LOAD", "CONFIG", "MENU", "BACK", "OK", "CANCEL",
             "NEXT", "HELP", "STATUS", "ITEM", "はい", "いいえ", "戻る", "決定", "セーブ", "ロード", "オート", "スキップ",
             "ログ", "設定", "メニュー", "閉じる", "次へ", "前へ"]


def _spaced_row(rng, font, size, t, max_w, min_gap=1.5, icons=False):
    """One row of separate items, `min_gap`-4 sizes apart: `t` split at its spaces, or else a speaker's name
    or buttons beside it. With `icons`, each item has a UI icon (size x size, not text) just before it and the
    items are closer: 0.3-1.5 sizes from one item to the next one's icon (\u25b6 AUTO \u25b6\u25b6 SKIP; on real screens the
    icons bridged the gap). Returns [(text, dx, icon_dx or None)] or None if nothing fits in `max_w`."""
    parts = [p for p in t.replace("\u3000", " ").split(" ") if p]
    if len(parts) < 2:
        if rng.random() < 0.5:  # a speaker's name, then their line
            parts = [t[: rng.randint(2, 5)], t]
        else:
            parts = rng.sample(ROW_ITEMS, rng.randint(2, 5))
    out, x = [], 0.0
    for p in parts:
        icon_dx = None
        if icons:
            icon_dx = int(x)
            x += size * (1.0 + rng.uniform(0.1, 0.35))
        width = font.getlength(p)
        if x + width > max_w:
            break
        out.append((p, int(x), icon_dx))
        x += width + size * (rng.uniform(0.3, 1.5) if icons else rng.uniform(min_gap, 4.0))
    return out if len(out) >= 2 else None


def _block(rng, corpus, fonts, kind, w, h, tight=False, spaced=False, spaced_gap=1.5, spaced_icons=0.0):
    """Lays out one block: returns (font, size, vertical, [(text, x, y, spacing)], (bw, bh), panel?,
    [(icon x, icon y)]) or None.
    `tight`: rows or columns almost touching (0-20% of the size apart), as in dense game dialogue.
    `spaced`: a horizontal block's rows hold separate items, each its own line (_spaced_row), with an icon
    before each item in `spaced_icons` of such blocks."""
    info = FontInfo.get(rng.choice(fonts))
    size = pick_screen_size(rng)
    vertical = kind == "vertical"
    if kind == "dialogue":
        texts = _texts(rng, corpus, info, False, rng.randint(1, 4))
    elif kind == "menu":
        texts = _texts(rng, corpus, info, False, rng.randint(3, 12), short=True)
    elif kind == "label":
        texts = _texts(rng, corpus, info, False, 1, max_len=rng.randint(2, 16))
    elif kind == "dense":
        size = rng.randint(9, 14)
        texts = _texts(rng, corpus, info, False, rng.randint(8, 30))
    elif kind == "title":  # a game logo, sign or big button: a few large characters
        size = rng.randint(32, 150)
        texts = _texts(rng, corpus, info, False, 1, max_len=rng.randint(2, 10))
    else:
        texts = _texts(rng, corpus, info, True, rng.randint(1, 6))
    if not texts:
        return None

    font, _ = info.load(size, rng)
    spots, icon_spots = [], []
    if vertical:
        longest = max(len(t) for t in texts)
        spacing = int(size * rng.uniform(0.0, 0.15))
        if longest * (size + spacing) > h * 0.9:
            texts = [t[: max(1, int(h * 0.9 / (size + spacing)))] for t in texts]
            longest = max(len(t) for t in texts)
        col_gap = int(size * (rng.uniform(0.05, 0.25) if tight else rng.uniform(0.3, 0.9)))
        bw = len(texts) * size + (len(texts) - 1) * col_gap
        bh = longest * (size + spacing)
        for ci, t in enumerate(texts):
            spots.append((t, bw - size - ci * (size + col_gap), 0, spacing))
    else:
        if max(font.getlength(t) for t in texts) > w * 0.92:
            texts = [t for t in texts if font.getlength(t) <= w * 0.92] or texts[:1]
            if font.getlength(texts[0]) > w * 0.92:
                return None
        line_gap = int(size * (rng.uniform(0.0, 0.2) if tight else rng.uniform(0.25, 0.9)))
        bw = int(max(font.getlength(t) for t in texts))
        bh = len(texts) * size + (len(texts) - 1) * line_gap
        icons = bool(spaced and spaced_icons) and rng.random() < spaced_icons
        for li, t in enumerate(texts):
            row = _spaced_row(rng, font, size, t, w * 0.92, spaced_gap, icons) if spaced else None
            for part, dx, icon_dx in row or [(t, 0, None)]:
                spots.append((part, dx, li * (size + line_gap), 0))
                if icon_dx is not None:
                    icon_spots.append((icon_dx, li * (size + line_gap)))
                bw = max(bw, dx + int(font.getlength(part)))
    panel = rng.random() < {"dialogue": 0.9, "menu": 0.8, "label": 0.4, "dense": 0.5, "vertical": 0.6, "title": 0.2}[kind]
    return font, size, vertical, spots, (bw, bh), panel, icon_spots


def _overlaps(box, taken):
    return any(box[0] < t[2] and t[0] < box[2] and box[1] < t[3] and t[1] < box[3] for t in taken)


def make_screen(rng, corpus, fonts, background_images=(), art_ratio=0.0, icon_ratio=0.0, styled_ratio=0.0,
                tight_ratio=0.0, spaced_ratio=0.0, spaced_gap=1.5, spaced_icons=0.0):
    """One synthetic screen: (PIL RGB image, lines). Line boxes are ink extents (plus stroke).

    `art_ratio` of screens get a procedural game-art background (art.py), `icon_ratio` get rows of UI
    icons (game_ui.py; never labels), and with `styled_ratio` a screen may open with a big stylized
    title and some blocks get game lettering (gradients, thick outlines, shadows, bouncing letters).
    `tight_ratio` of blocks have rows (or columns) almost touching, as dense game dialogue does.
    `spaced_ratio` of blocks set separate items on one row, `spaced_gap`-4 text sizes apart (buttons, a
    name beside its line), each labelled as its own line; `spaced_icons` of those blocks put an unlabelled UI
    icon just before each item, with the items closer together. At 0 none of them draws a random number, so
    existing seeds give the same screens."""
    corpus = as_corpus(corpus)
    W, H = rng.choice(SCREEN_SIZES)
    if art_ratio and rng.random() < art_ratio:
        from art import art_background
        img = art_background(rng, W, H)
    elif background_images and rng.random() < 0.5:
        img = Image.open(rng.choice(background_images)).convert("RGB").resize((W, H))
    else:
        img = make_background(rng, W, H)
    draw_clutter(rng, img)
    if icon_ratio and rng.random() < icon_ratio:
        from game_ui import draw_icon_rows
        draw_icon_rows(rng, img)
    draw = ImageDraw.Draw(img)

    taken, lines = [], []
    for bi in range(rng.choice([1, 1, 2, 2, 3, 4, 5, 6, 8])):
        kind = "title" if styled_ratio and bi == 0 and rng.random() < styled_ratio else None
        tight = bool(tight_ratio) and rng.random() < tight_ratio
        spaced = bool(spaced_ratio) and rng.random() < spaced_ratio
        b = _block(rng, corpus, fonts, kind or pick(rng, BLOCK_KINDS), W, H, tight, spaced, spaced_gap, spaced_icons)
        if b is None:
            continue
        font, size, vertical, spots, (bw, bh), panel, icon_spots = b
        pad = int(size * rng.uniform(0.4, 1.0)) if panel else 2
        for _ in range(20):  # find a free spot
            x0 = rng.randint(pad + 2, max(pad + 3, W - bw - pad - 2))
            y0 = rng.randint(pad + 2, max(pad + 3, H - bh - pad - 2))
            outer = [x0 - pad, y0 - pad, x0 + bw + pad, y0 + bh + pad]
            if not _overlaps(outer, taken):
                break
        else:
            continue
        taken.append(outer)
        bg = draw_panel(rng, img, outer, size) if panel else img.getpixel((min(W - 1, x0 + 1), min(H - 1, y0 + 1)))
        draw = ImageDraw.Draw(img)
        color = random_color(rng, dark=luminance(bg) > 128)
        stroke = rng.choice([0, 0, 0, 1, 2]) if size >= 14 else rng.choice([0, 0, 0, 1])
        stroke_color = random_color(rng, dark=luminance(color) > 128)
        shadow = rng.random() < 0.2
        style = None
        if styled_ratio and (kind == "title" or rng.random() < styled_ratio * 0.4):
            from game_ui import draw_fancy_char, fancy_style
            style = fancy_style(rng, size)
            phase = rng.uniform(0.6, 1.6)
        if icon_spots:  # never labelled: the detector must split the items at them
            from game_ui import _icon
            for ix, iy in icon_spots:
                _icon(draw, rng, x0 + ix, y0 + iy, size, color, bg)
        for t, dx, dy, spacing in spots:
            if vertical:
                placed, _ = layout_vertical(font, size, t, x0 + dx, y0 + dy, spacing)
            else:
                placed, _ = layout_horizontal(font, t, x0 + dx, y0 + dy)
            if not placed:
                continue
            if style:  # game lettering; letters of a horizontal line may bounce
                drawn = []
                for k, (ch, _, (px, py)) in enumerate(placed):
                    bounce = 0 if vertical else style["bounce"] * math.sin(k * phase)
                    box = draw_fancy_char(img, font, ch, (px, py + bounce), style)
                    if box is not None:
                        drawn.append((ch, box))
                draw = ImageDraw.Draw(img)
            else:
                for ch, _, (px, py) in placed:
                    if shadow:
                        off = max(1, size // 12)
                        draw.text((px + off, py + off), ch, font=font, fill=(0, 0, 0))
                    draw.text((px, py), ch, font=font, fill=color, stroke_width=stroke, stroke_fill=stroke_color)
                drawn = [(ch, [bb[0] - stroke, bb[1] - stroke, bb[2] + stroke, bb[3] + stroke]) for ch, bb, _ in placed]
            if not drawn:
                continue
            chars = []
            for ch, bb in drawn:
                bb = [int(round(v)) for v in bb]
                chars.append({"char": ch, "bbox": [max(0, min(bb[0], W)), max(0, min(bb[1], H)),
                                                   max(0, min(bb[2], W)), max(0, min(bb[3], H))]})
            lines.append({"text": "".join(c["char"] for c in chars), "is_vertical": vertical, "size": size,
                          "bbox": union([c["bbox"] for c in chars]), "chars": chars})

    if rng.random() < 0.15:
        img = img.filter(ImageFilter.GaussianBlur(rng.uniform(0.3, 0.8)))
    return img, lines


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--count", type=int, default=8)
    ap.add_argument("--seed", type=int, default=1000)
    ap.add_argument("--art-ratio", type=float, default=0.0, help="share of screens on procedural game-art backgrounds")
    ap.add_argument("--icon-ratio", type=float, default=0.0, help="share of screens with rows of UI icons (not text)")
    ap.add_argument("--tight-ratio", type=float, default=0.0, help="share of blocks with rows almost touching")
    ap.add_argument("--spaced-ratio", type=float, default=0.0,
                    help="share of blocks with separate items far apart on one row (each its own line)")
    ap.add_argument("--spaced-gap", type=float, default=1.5, help="those items are at least this many text sizes apart")
    ap.add_argument("--spaced-icons", type=float, default=0.0,
                    help="share of spaced blocks with a UI icon before each item (items closer together)")
    ap.add_argument("--styled-ratio", type=float, default=0.0,
                    help="chance of a stylized title per screen; blocks get game lettering at 0.4x this")
    ap.add_argument("--draw", action="store_true", help="also write <stem>.boxes.jpg with line boxes drawn")
    ap.add_argument("--background-dir", type=Path, help="text-free images to use as backgrounds half the time")
    args = ap.parse_args()

    rng = random.Random(args.seed)
    corpus, fonts = Corpus.default(), find_fonts()
    bgs = sorted(str(p) for p in args.background_dir.iterdir()) if args.background_dir else ()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for i in range(args.count):
        img, lines = make_screen(rng, corpus, fonts, bgs, art_ratio=args.art_ratio, icon_ratio=args.icon_ratio,
                                 styled_ratio=args.styled_ratio, tight_ratio=args.tight_ratio,
                                 spaced_ratio=args.spaced_ratio, spaced_gap=args.spaced_gap,
                                 spaced_icons=args.spaced_icons)
        stem = f"{i:06d}"
        img.save(out / f"{stem}.png")
        gt = {"image": f"{stem}.png", "width": img.width, "height": img.height, "lines": lines}
        (out / f"{stem}.json").write_text(json.dumps(gt, ensure_ascii=False, indent=1), encoding="utf-8")
        if args.draw:
            vis = img.copy()
            d = ImageDraw.Draw(vis)
            for line in lines:
                d.rectangle(line["bbox"], outline=(255, 0, 255) if line["is_vertical"] else (0, 255, 0))
            vis.save(out / f"{stem}.boxes.jpg", quality=85)
    print(f"wrote {args.count} screens to {out}")


if __name__ == "__main__":
    main()
