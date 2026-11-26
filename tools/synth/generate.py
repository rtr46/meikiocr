# ./tools/synth/generate.py
"""
Synthetic benchmark/training data generator for meikiocr.

Renders Japanese text (horizontal dialog boxes and vertical columns) onto
game-like backgrounds and writes, for each sample, an image plus a ground-truth
JSON file with per-line and per-character boxes.

Usage:
    python tools/synth/generate.py --out bench/data/synth --count 200 --seed 0

Ground truth schema (one JSON per image, same stem as the image):
    {
      "image": "000000.png",
      "width": 1280, "height": 720,
      "lines": [                         # in reading order
        {"text": "...", "is_vertical": false,
         "bbox": [x1, y1, x2, y2],       # union of the line's char boxes
         "chars": [{"char": "あ", "bbox": [x1, y1, x2, y2]}, ...]}
      ]
    }

Whitespace is rendered (as spacing) but never appears in "text" or "chars",
because the recognizer never outputs it either.

Generation is deterministic for a given --seed, font list and Pillow version.
"""

import argparse
import json
import os
import random
import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageFilter, ImageFont

HERE = Path(__file__).resolve().parent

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

# Characters that need rotated/vertical glyph forms in vertical text. Pillow
# can't apply the OpenType 'vert' feature without libraqm, so vertical lines
# simply drop them.
VERTICAL_UNSUPPORTED = set("ー「」『』（）()…～〜―-")
# Punctuation that sits in the top-right of its cell in vertical text.
VERTICAL_TOP_RIGHT = set("、。")

IMAGE_SIZES = [(1280, 720), (960, 544), (1920, 1080), (800, 600), (1024, 768)]


def load_corpus(path):
    with open(path, encoding="utf-8") as f:
        return [line.strip() for line in f if line.strip()]


def find_fonts(explicit):
    if explicit:
        fonts = [f for f in explicit if os.path.exists(f)]
        missing = [f for f in explicit if not os.path.exists(f)]
        if missing:
            print(f"warning: fonts not found: {missing}", file=sys.stderr)
    else:
        fonts = [f for f in DEFAULT_FONT_CANDIDATES if os.path.exists(f)]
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


# --- text layout -------------------------------------------------------------

_INK_CACHE = {}


def ink_bbox(font, ch):
    """Tight ink bbox of `ch` relative to the draw origin (Pillow's getbbox
    reports the advance width horizontally, not the ink)."""
    key = (font.path, font.size, ch)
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


# --- sample ------------------------------------------------------------------

def make_sample(rng, corpus, fonts, vertical_ratio):
    W, H = rng.choice(IMAGE_SIZES)
    # "pixel" style: render small, upscale with nearest neighbour at the end
    pixel_scale = rng.choice([2, 3]) if rng.random() < 0.15 else 1
    w, h = W // pixel_scale, H // pixel_scale

    img = make_background(rng, w, h)
    draw = ImageDraw.Draw(img)
    font_path = rng.choice(fonts)
    is_vertical = rng.random() < vertical_ratio

    # text box panel (common in games); its color drives text contrast
    panel = rng.random() < 0.7
    panel_color = random_color(rng, dark=rng.random() < 0.7)

    if is_vertical:
        n_cols = rng.randint(1, 4)
        texts = []
        for _ in range(n_cols):
            t = "".join(c for c in rng.choice(corpus) if c not in VERTICAL_UNSUPPORTED)
            texts.append(t or "あ")
        longest = max(len(t) for t in texts)
        spacing_frac = rng.uniform(0.0, 0.15)
        max_size = int((h * 0.9) / (longest * (1 + spacing_frac)))
        size = max(10, min(rng.randint(14, 48) // pixel_scale or 10, max_size))
        spacing = int(size * spacing_frac)
        col_gap = int(size * rng.uniform(0.3, 0.9))
        block_w = n_cols * size + (n_cols - 1) * col_gap
        block_h = longest * (size + spacing)
        x0 = rng.randint(4, max(5, w - block_w - 4))
        y0 = rng.randint(4, max(5, h - block_h - 4))
    else:
        n_lines = rng.randint(1, 4)
        texts = [rng.choice(corpus) for _ in range(n_lines)]
        size = rng.randint(14, 48) // pixel_scale
        size = max(8 if pixel_scale > 1 else 12, size)
        font_probe = ImageFont.truetype(font_path, size)
        longest_px = max(font_probe.getlength(t) for t in texts)
        if longest_px > w * 0.92:
            size = max(8, int(size * (w * 0.92) / longest_px))
        line_gap = int(size * rng.uniform(0.3, 0.9))
        font_probe = ImageFont.truetype(font_path, size)
        block_w = int(max(font_probe.getlength(t) for t in texts))
        block_h = n_lines * size + (n_lines - 1) * line_gap
        x0 = rng.randint(4, max(5, w - block_w - 4))
        y0 = rng.randint(4, max(5, h - block_h - 4)) if rng.random() < 0.5 else max(4, h - block_h - rng.randint(8, max(9, h // 8)))

    font = ImageFont.truetype(font_path, size)

    if panel:
        pad = int(size * 0.6)
        draw.rectangle([x0 - pad, y0 - pad, x0 + block_w + pad, y0 + block_h + pad], fill=panel_color,
                       outline=random_color(rng, rng.random() < 0.5) if rng.random() < 0.5 else None,
                       width=max(1, size // 10))
        bg_lum = luminance(panel_color)
    else:
        bg_lum = luminance(img.getpixel((min(w - 1, x0 + 1), min(h - 1, y0 + 1))))

    text_color = random_color(rng, dark=bg_lum > 128)
    stroke = rng.choice([0, 0, 0, 1, 2]) if pixel_scale == 1 else 0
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
    if rng.random() < 0.2:
        img = img.filter(ImageFilter.GaussianBlur(rng.uniform(0.3, 1.0)))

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
            "bbox": union([c["bbox"] for c in chars]),
            "chars": chars,
        })

    meta = {"font": os.path.basename(font_path), "font_size": size * pixel_scale,
            "pixel_scale": pixel_scale, "stroke": stroke, "shadow": shadow, "panel": panel}
    return img, out_lines, meta


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True, help="Output directory")
    ap.add_argument("--count", type=int, default=200)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--vertical-ratio", type=float, default=0.35)
    ap.add_argument("--corpus", default=str(HERE / "corpus.txt"))
    ap.add_argument("--font", action="append", help="Font file (repeatable). Defaults to system JP fonts.")
    ap.add_argument("--jpeg", action="store_true", help="Save as JPEG (random quality 60-95) instead of PNG")
    args = ap.parse_args()

    rng = random.Random(args.seed)
    corpus = load_corpus(args.corpus)
    fonts = find_fonts(args.font)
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

    print(f"wrote {args.count} samples to {out} using {len(fonts)} font(s)")


if __name__ == "__main__":
    main()
