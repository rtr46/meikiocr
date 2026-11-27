# ./tools/synth/art.py
"""Procedural game-art backgrounds with no text in them, as hard negatives for the text detector.

The plain backgrounds in generate.py (flat colours, gradients, noise, rectangles) never show the
detector what real game art looks like, and the first trained detector boxed dithered scenery,
outlined illustrations and pixel-art faces as text. These imitate that art:
    dither    a smooth scene quantized to a small palette with ordered (Bayer) dithering, sometimes
              with PC-98-style dark scanlines
    pixel     a low-resolution scene with a limited palette and dark outlines, scaled up with nearest
    cartoon   flat-filled blobs, ellipses and polygons with thick outlines, plus simple characters
              (heads on bodies with eyes), hatching and speed lines
    foliage   dense small strokes and leaves: grass, trees, rubble (lots of short high-contrast edges)
    strokes   scattered clusters of short brush strokes about the size of a character, never in rows
`art_background(rng, w, h)` picks one or layers two.
"""

import math

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

BAYER4 = (np.array([[0, 8, 2, 10], [12, 4, 14, 6], [3, 11, 1, 9], [15, 7, 13, 5]], np.float32) + 0.5) / 16


def _color(rng, lo=0, hi=255):
    return tuple(rng.randint(lo, hi) for _ in range(3))


def _smooth_scene(rng, w, h):
    """A blurry painted scene as float32 RGB in [0, 255]: gradient sky, a few big soft shapes."""
    img = Image.new("RGB", (w, h), _color(rng))
    grad = Image.linear_gradient("L").resize((w, h))
    if rng.random() < 0.5:
        grad = grad.transpose(Image.Transpose.ROTATE_90).resize((w, h))
    img = Image.composite(Image.new("RGB", (w, h), _color(rng)), img, grad)
    d = ImageDraw.Draw(img)
    for _ in range(rng.randint(4, 14)):
        x, y = rng.randint(-w // 4, w), rng.randint(-h // 4, h)
        s = rng.randint(min(w, h) // 10, min(w, h) // 2)
        if rng.random() < 0.5:
            d.ellipse([x, y, x + s, y + int(s * rng.uniform(0.3, 1.5))], fill=_color(rng))
        else:
            d.polygon([(x + rng.randint(-s, s), y + rng.randint(-s, s)) for _ in range(rng.randint(3, 7))], fill=_color(rng))
    img = img.filter(ImageFilter.GaussianBlur(rng.uniform(2, 12)))
    return np.asarray(img, np.float32)


def dither(rng, w, h):
    """Ordered (Bayer) dithering of a scene to a few levels per channel: the PC-98 / early-PC look."""
    scene = (np.asarray(cartoon(rng, w, h), np.float32) if rng.random() < 0.5 else _smooth_scene(rng, w, h))
    levels = rng.choice([2, 3, 4])
    cell = rng.choice([1, 1, 2])
    th = np.tile(BAYER4, (h // (4 * cell) + 1, w // (4 * cell) + 1))
    th = np.kron(th, np.ones((cell, cell), np.float32))[:h, :w, None]
    step = 255.0 / (levels - 1)
    out = np.floor(scene / step + th) * step
    if rng.random() < 0.4:  # PC-98 / CRT scanlines
        out[1::2] *= rng.uniform(0.3, 0.8)
    return Image.fromarray(np.clip(out, 0, 255).astype(np.uint8))


def pixel(rng, w, h):
    f = rng.choice([3, 4, 6, 8])
    sw, sh = max(8, w // f), max(8, h // f)
    small = cartoon(rng, sw, sh, outline=1) if rng.random() < 0.5 else Image.fromarray(
        _smooth_scene(rng, sw, sh).astype(np.uint8))
    small = small.quantize(colors=rng.choice([8, 16, 32]), method=Image.Quantize.MEDIANCUT).convert("RGB")
    if rng.random() < 0.6:  # sprite-like dark outlines on colour edges
        edges = np.asarray(small.filter(ImageFilter.FIND_EDGES).convert("L")) > 40
        a = np.asarray(small).copy()
        a[edges] = (np.asarray(a[edges], np.float32) * 0.25).astype(np.uint8)
        small = Image.fromarray(a)
    return small.resize((sw * f, sh * f), Image.NEAREST).crop((0, 0, w, h)).resize((w, h), Image.NEAREST)


def _character(d, rng, x, y, s, outline, width):
    """A simple cartoon figure: body, head, eyes, maybe hair and arms."""
    body = _color(rng)
    d.rounded_rectangle([x - s * 0.5, y + s * 0.8, x + s * 0.5, y + s * 2.2], radius=int(s * 0.3), fill=body,
                        outline=outline, width=width)
    d.ellipse([x - s * 0.6, y - s * 0.4, x + s * 0.6, y + s * 0.9], fill=_color(rng, 150, 255), outline=outline, width=width)
    if rng.random() < 0.7:
        d.chord([x - s * 0.65, y - s * 0.5, x + s * 0.65, y + s * 0.5], 180, 360, fill=_color(rng, 0, 160),
                outline=outline, width=width)
    for ex in (-0.25, 0.25):
        e = s * rng.uniform(0.08, 0.18)
        d.ellipse([x + ex * s - e, y + s * 0.25 - e, x + ex * s + e, y + s * 0.25 + e * 1.4], fill=outline)
    if rng.random() < 0.5:
        d.arc([x - s * 0.2, y + s * 0.4, x + s * 0.2, y + s * 0.7], 0, 180, fill=outline, width=width)


def cartoon(rng, w, h, outline=None):
    img = Image.fromarray(_smooth_scene(rng, w, h).astype(np.uint8))
    d = ImageDraw.Draw(img)
    ink = (0, 0, 0) if rng.random() < 0.8 else _color(rng, 0, 80)
    width = outline or max(1, int(min(w, h) * rng.uniform(0.003, 0.01)))
    for _ in range(rng.randint(5, 25)):
        x, y = rng.randint(0, w), rng.randint(0, h)
        s = rng.randint(max(4, min(w, h) // 30), max(5, min(w, h) // 5))
        k = rng.random()
        if k < 0.3:
            d.ellipse([x, y, x + s, y + int(s * rng.uniform(0.5, 1.5))], fill=_color(rng), outline=ink, width=width)
        elif k < 0.55:
            d.polygon([(x + rng.randint(-s, s), y + rng.randint(-s, s)) for _ in range(rng.randint(3, 8))],
                      fill=_color(rng), outline=ink, width=width)
        elif k < 0.8:
            _character(d, rng, x, y, s / 2, ink, width)
        elif k < 0.9:  # hatching
            for i in range(rng.randint(5, 20)):
                o = i * rng.randint(2, 6)
                d.line([x + o, y, x + o - s // 3, y + s // 2], fill=ink, width=max(1, width // 2))
        else:  # speed lines from a point
            for _ in range(rng.randint(8, 30)):
                a = rng.uniform(0, 2 * math.pi)
                r0, r1 = s * rng.uniform(0.3, 0.6), s * rng.uniform(1.0, 2.5)
                d.line([x + r0 * math.cos(a), y + r0 * math.sin(a), x + r1 * math.cos(a), y + r1 * math.sin(a)],
                       fill=ink, width=max(1, width // 2))
    return img


def foliage(rng, w, h):
    img = Image.fromarray(_smooth_scene(rng, w, h).astype(np.uint8))
    d = ImageDraw.Draw(img)
    base = np.array(_color(rng, 20, 200))
    for _ in range(rng.randint(300, 2500)):
        x, y = rng.randint(0, w), rng.randint(0, h)
        s = rng.randint(2, max(3, min(w, h) // 40))
        c = tuple(int(v) for v in np.clip(base + np.array([rng.randint(-60, 60) for _ in range(3)]), 0, 255))
        if rng.random() < 0.5:
            a = rng.uniform(-math.pi, 0)
            d.line([x, y, x + s * math.cos(a), y + s * math.sin(a)], fill=c, width=rng.randint(1, 2))
        else:
            d.ellipse([x, y, x + s, y + s * rng.uniform(0.4, 1.0)], fill=c, outline=(0, 0, 0) if rng.random() < 0.3 else None)
    return img


def strokes(rng, w, h):
    img = Image.fromarray(_smooth_scene(rng, w, h).astype(np.uint8))
    d = ImageDraw.Draw(img)
    for _ in range(rng.randint(10, 80)):
        cx, cy = rng.randint(0, w), rng.randint(0, h)
        s = rng.randint(8, 48)
        c = _color(rng)
        for _ in range(rng.randint(1, 4)):  # one cluster: a few short strokes, not a glyph row
            x0, y0 = cx + rng.randint(-s // 2, s // 2), cy + rng.randint(-s // 2, s // 2)
            pts = [(x0, y0)]
            for _ in range(rng.randint(1, 3)):
                pts.append((pts[-1][0] + rng.randint(-s // 2, s // 2), pts[-1][1] + rng.randint(-s // 2, s // 2)))
            d.line(pts, fill=c, width=max(1, s // rng.randint(6, 12)))
    return img


KINDS = [("dither", dither, 0.25), ("pixel", pixel, 0.25), ("cartoon", cartoon, 0.25), ("foliage", foliage, 0.15),
         ("strokes", strokes, 0.1)]


def art_background(rng, w, h):
    """A random text-free game-art-like RGB image of size w x h (sometimes two kinds blended by a mask)."""
    def one():
        r = rng.random()
        for _, f, p in KINDS:
            r -= p
            if r <= 0:
                return f(rng, w, h)
        return KINDS[-1][1](rng, w, h)

    img = one()
    if rng.random() < 0.3:
        mask = Image.linear_gradient("L").resize((w, h)).filter(ImageFilter.GaussianBlur(rng.uniform(0, 20)))
        img = Image.composite(one(), img, mask)
    return img
