# ./bench/compare_shots.py
"""
Draw two model packages' line boxes on screenshots, side by side (the README's benchmark pictures).

With ground truth (<stem>.json beside the image), each box is coloured by how its line was read (matched as in
evaluate.py, --iou): green exactly, yellow up to a third of its characters wrong, red worse or a box on no
labelled line. A labelled line that no box found is outlined in magenta, and the header gives the page CER. Its "ignore"
regions are outlined in grey, and a box mostly inside one is left out, as evaluate.py does.
Without it, boxes are cyan and the header counts lines and characters. --text adds the lines each side read
under it; --crop shows one region of the screen at a larger scale.

    python bench/compare_shots.py bench/data/real-game/011.jpg --package "rtr46's models=DIR" \
        --package "new models=DIR" --out docs/images/benchmark/011.jpg
    python bench/compare_shots.py shots/*.jpg --package ... --package ... --text 8 --out shots/compared/

A package is a directory with detect.onnx, recognize.onnx and recognize-vertical.onnx. With several images,
--out is a directory.
"""

import argparse
import json
import re
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from engines import PythonEngine  # noqa: E402
from evaluate import normalize_text  # noqa: E402
from metrics import edit_distance, match_boxes  # noqa: E402
from metrics import inside as share_inside  # noqa: E402

GREEN, YELLOW, RED, MAGENTA, CYAN = (60, 180, 60), (0, 200, 255), (40, 40, 230), (200, 0, 200), (230, 200, 0)  # BGR
GREY = (150, 150, 150)
FONTS = ["C:/Windows/Fonts/YuGothM.ttc", "C:/Windows/Fonts/meiryo.ttc", "C:/Windows/Fonts/msgothic.ttc",
         "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc", "/System/Library/Fonts/Hiragino Sans GB.ttc"]


def line_colours(gt_lines, results, det_boxes, iou):
    """(colour per predicted box, indices of the labelled lines no box found)."""
    gt_text = [normalize_text(l["text"]) for l in gt_lines]
    matched = match_boxes([l["bbox"] for l in gt_lines], [b["bbox"] for b in det_boxes], iou)
    colours = [RED] * len(det_boxes)
    for gi, pi in matched.items():
        err = edit_distance(gt_text[gi], normalize_text(results[pi]["text"]))
        colours[pi] = GREEN if err == 0 else YELLOW if err <= len(gt_text[gi]) / 3 else RED
    return colours, [gi for gi in range(len(gt_lines)) if gi not in matched]


def page_cer(gt_lines, results):
    gt = "".join(normalize_text(l["text"]) for l in gt_lines)
    return edit_distance(gt, "".join(normalize_text(r["text"]) for r in results)) / max(1, len(gt))


def drop_ignored(results, det_boxes, ignore):
    """Leave out the lines whose box lies mostly inside an ignore region, as evaluate.py does."""
    keep = [i for i, b in enumerate(det_boxes) if not any(share_inside(b["bbox"], r) > 0.5 for r in ignore)]
    return [results[i] for i in keep], [det_boxes[i] for i in keep]


def inside(box, crop):
    """Is the box's centre inside the crop (x1, y1, x2, y2)?"""
    cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
    return crop[0] <= cx < crop[2] and crop[1] <= cy < crop[3]


def strip(width, height, lines, font):
    """A dark strip with lines of (text, BGR colour) in a Japanese font; text that doesn't fit ends in '…'."""
    from PIL import Image, ImageDraw

    img = Image.new("RGB", (width, height), (32, 32, 32))
    d = ImageDraw.Draw(img)
    pad, step = round(font.size * 0.6), round(font.size * 1.4)
    for i, (text, (b, g, r)) in enumerate(lines):
        while text and font.getlength(text) > width - 2 * pad:
            text = text[:-2] + "…"
        d.text((pad, pad + i * step), text, font=font, fill=(r, g, b))
    return cv2.cvtColor(np.asarray(img), cv2.COLOR_RGB2BGR)


def side(image, crop, gt_lines, results, det_boxes, iou, title, width, font, text_lines, ignore=()):
    x1, y1, x2, y2 = crop
    out = image.copy()
    t = max(1, round((x2 - x1) / width * 2))
    for r in ignore:
        cv2.rectangle(out, *_corners(r), GREY, max(1, t - 1))
    results, det_boxes = drop_ignored(results, det_boxes, ignore)
    if gt_lines is not None:
        colours, missed = line_colours(gt_lines, results, det_boxes, iou)
        for gi in missed:
            cv2.rectangle(out, *_corners(gt_lines[gi]["bbox"]), MAGENTA, max(1, t - 1))
        head = f"{title}: page CER {page_cer(gt_lines, results):.2f}"
    else:
        colours = [CYAN] * len(det_boxes)
        head = f"{title}: {len(results)} lines, {sum(len(r['text']) for r in results)} characters"
    for b, c in zip(det_boxes, colours):
        cv2.rectangle(out, *_corners(b["bbox"]), c, t)
    out = out[y1:y2, x1:x2]
    out = cv2.resize(out, (width, round(out.shape[0] * width / out.shape[1])),
                     interpolation=cv2.INTER_AREA if out.shape[1] > width else cv2.INTER_CUBIC)
    parts = [strip(width, round(font.size * 2.2), [(head, (255, 255, 255))], font), out]
    if text_lines:
        shown = [(r["text"], c) for r, b, c in zip(results, det_boxes, colours) if inside(b["bbox"], crop)]
        rows = shown[:text_lines] + ([(f"… {len(shown) - text_lines} more lines", (160, 160, 160))]
                                     if len(shown) > text_lines else [])
        parts.append(strip(width, round(font.size * (1.2 + 1.4 * text_lines + (1.4 if len(shown) > text_lines else 0))),
                           rows, font))
    return np.vstack(parts)


def _corners(bbox):
    x1, y1, x2, y2 = map(int, bbox)
    return (x1, y1), (x2, y2)


def read_image(path):
    """cv2.imread can't open non-ASCII paths on Windows."""
    return cv2.imdecode(np.fromfile(str(path), np.uint8), cv2.IMREAD_COLOR)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("images", nargs="+", help="Screenshots; a <stem>.json beside one is its ground truth")
    ap.add_argument("--package", action="append", required=True, metavar="TITLE=DIR", help="Two (left, then right)")
    ap.add_argument("--out", required=True, help="Output image (.jpg or .png), or a directory for several images")
    ap.add_argument("--iou", type=float, default=0.3)
    ap.add_argument("--width", type=int, default=1000, help="Width of each side in the output")
    ap.add_argument("--crop", help="x1,y1,x2,y2 in image pixels: show only this region (one image)")
    ap.add_argument("--text", type=int, default=0, metavar="N", help="List up to N lines each side read (in the crop)")
    ap.add_argument("--font", help="A font with Japanese glyphs for the text (default: a system one)")
    args = ap.parse_args()

    from PIL import ImageFont

    font_path = args.font or next((f for f in FONTS if Path(f).exists()), None)
    if font_path is None:
        sys.exit("error: no Japanese font found; pass --font")
    font = ImageFont.truetype(font_path, round(args.width / 46))
    engines = []
    for spec in args.package:
        title, d = spec.split("=", 1)
        engines.append((title, PythonEngine("CPUExecutionProvider", models={
            "det_model": str(Path(d) / "detect.onnx"), "rec_model": str(Path(d) / "recognize.onnx"),
            "vrec_model": str(Path(d) / "recognize-vertical.onnx")})))

    for name in args.images:
        path = Path(name)
        gt_path = path.with_suffix(".json")
        gt = json.loads(gt_path.read_text(encoding="utf-8")) if gt_path.exists() else {}
        gt_lines, ignore = gt.get("lines"), gt.get("ignore") or []
        image = read_image(path)
        h, w = image.shape[:2]
        crop = tuple(int(v) for v in args.crop.split(",")) if args.crop else (0, 0, w, h)
        sides = []
        for title, engine in engines:
            results, det_boxes, _ = engine.run(image)
            sides.append(side(image, crop, gt_lines, results, det_boxes, args.iou, title, args.width, font, args.text,
                              ignore))
        height = max(s.shape[0] for s in sides)
        sides = [np.vstack([s, np.full((height - s.shape[0], s.shape[1], 3), 32, np.uint8)]) for s in sides]
        gap = np.full((height, 8, 3), 255, np.uint8)
        combined = np.hstack([x for s in sides for x in (s, gap)][:-1])
        out = Path(args.out)
        if len(args.images) > 1:
            out = out / (re.sub(r"[^A-Za-z0-9_.-]+", "_", path.stem).strip("_")[:60] + ".jpg")
        out.parent.mkdir(parents=True, exist_ok=True)
        ok, buf = cv2.imencode(out.suffix or ".jpg", combined, [cv2.IMWRITE_JPEG_QUALITY, 85])
        buf.tofile(str(out))
        print(f"wrote {out}")


if __name__ == "__main__":
    main()
