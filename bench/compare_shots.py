# ./bench/compare_shots.py
"""
Draw two model packages' line boxes on labelled screenshots, side by side (the README's benchmark pictures).

Each box is coloured by how its line was read against the ground truth (matched as in evaluate.py, --iou):
green exactly, yellow up to a third of its characters wrong, red worse or a box on no labelled line. A labelled
line that no box found is outlined in magenta. The header gives each side's page CER.

    python bench/compare_shots.py bench/data/real-game/011.jpg --package "rtr46's models=DIR" \
        --package "new models=DIR" --out docs/images/benchmark/011.jpg

A package is a directory with detect.onnx, recognize.onnx and recognize-vertical.onnx.
"""

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from engines import PythonEngine  # noqa: E402
from evaluate import normalize_text  # noqa: E402
from metrics import edit_distance, match_boxes  # noqa: E402

GREEN, YELLOW, RED, MAGENTA = (60, 180, 60), (0, 200, 255), (40, 40, 230), (200, 0, 200)  # BGR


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


def draw(image, gt_lines, results, det_boxes, iou, title):
    out = image.copy()
    colours, missed = line_colours(gt_lines, results, det_boxes, iou)
    t = max(2, round(max(image.shape[:2]) / 600))
    for gi in missed:
        x1, y1, x2, y2 = map(int, gt_lines[gi]["bbox"])
        cv2.rectangle(out, (x1, y1), (x2, y2), MAGENTA, max(1, t - 1))
    for b, c in zip(det_boxes, colours):
        x1, y1, x2, y2 = map(int, b["bbox"])
        cv2.rectangle(out, (x1, y1), (x2, y2), c, t)
    header = np.full((round(image.shape[1] / 22), image.shape[1], 3), 32, np.uint8)
    scale = header.shape[0] / 40
    text = f"{title}: page CER {page_cer(gt_lines, results):.2f}"
    cv2.putText(header, text, (round(12 * scale), round(28 * scale)), cv2.FONT_HERSHEY_SIMPLEX, scale,
                (255, 255, 255), max(1, round(2 * scale)), cv2.LINE_AA)
    return np.vstack([header, out])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("image", help="A screenshot with its ground-truth <stem>.json beside it")
    ap.add_argument("--package", action="append", required=True, metavar="TITLE=DIR", help="Two (left, then right)")
    ap.add_argument("--out", required=True, help="Output image (.jpg or .png)")
    ap.add_argument("--iou", type=float, default=0.3)
    ap.add_argument("--width", type=int, default=1000, help="Width of each side in the output")
    args = ap.parse_args()

    path = Path(args.image)
    with open(path.with_suffix(".json"), encoding="utf-8") as f:
        gt_lines = json.load(f)["lines"]
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    sides = []
    for spec in args.package:
        title, d = spec.split("=", 1)
        engine = PythonEngine("CPUExecutionProvider", models={
            "det_model": str(Path(d) / "detect.onnx"), "rec_model": str(Path(d) / "recognize.onnx"),
            "vrec_model": str(Path(d) / "recognize-vertical.onnx")})
        results, det_boxes, _ = engine.run(image)
        side = draw(image, gt_lines, results, det_boxes, args.iou, title)
        sides.append(cv2.resize(side, (args.width, round(side.shape[0] * args.width / side.shape[1])),
                                interpolation=cv2.INTER_AREA))
    gap = np.full((sides[0].shape[0], 8, 3), 255, np.uint8)
    combined = np.hstack([sides[0], gap, *sides[1:]]) if len(sides) > 1 else sides[0]
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(args.out, combined, [cv2.IMWRITE_JPEG_QUALITY, 85])
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
