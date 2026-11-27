# ./tools/label/prefill.py
"""
Pre-fill ground-truth JSON for real screenshots from meikiocr's own output, for hand correction.

Usage:
    python tools/label/prefill.py bench/data/real            # label every image without a <stem>.json
    python tools/label/prefill.py bench/data/real --vis      # also draw numbered line boxes into <dir>/_vis/
    python tools/label/prefill.py bench/data/real --overwrite
    # pre-fill from trained models, plus the lines only the default models find
    python tools/label/prefill.py bench/data/real --det-model det-seg.onnx --vrec-model vrec.onnx --also-default

Writes <stem>.json next to each image, in the benchmark's ground-truth schema (see docs/benchmark.md):

    {"image": "x.png", "width": W, "height": H,
     "lines": [{"text": "...", "is_vertical": false, "bbox": [x1, y1, x2, y2],
                "chars": [{"char": "あ", "bbox": [x1, y1, x2, y2]}]}],
     "meta": {"source": "prefill", "reviewed": false, ...}}

With --also-default, a line the default models find that overlaps none of the first pipeline's lines
(IoU < 0.3) is added too, so that neither pipeline's misses are baked into the labels. Each line records
which pipeline it came from ("src": "main" or "default").

Then correct each file by hand: fix "text", delete false lines, add missed lines (a "bbox" and "text" are
enough; "chars" is optional), keep "lines" in reading order, and set "meta.reviewed" to true.
bench/evaluate.py warns about files that are still unreviewed, because scoring the model against its own
unchecked output measures nothing.
"""

import argparse
import json
import re
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from meikiocr import MeikiOCR, __version__  # noqa: E402

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}


def union_box(boxes):
    return [min(b[0] for b in boxes), min(b[1] for b in boxes), max(b[2] for b in boxes), max(b[3] for b in boxes)]


def _iou(a, b):
    w = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    h = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = w * h
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def merge_lines(main, extra, iou_threshold=0.3):
    """`main` lines plus the `extra` lines that overlap none of them, each tagged with its source."""
    out = [dict(l, src="main") for l in main]
    out += [dict(l, src="default") for l in extra if not any(_iou(l["bbox"], m["bbox"]) >= iou_threshold for m in main)]
    return out


def to_ground_truth(image_name, width, height, results, det_boxes):
    """Turns run_ocr output (index-aligned with run_detection) into a ground-truth dict. Empty lines are dropped."""
    lines = []
    for res, det in zip(results, det_boxes):
        if not res["text"]:
            continue
        chars = [{"char": c["char"], "bbox": c["bbox"]} for c in res["chars"]]
        lines.append({
            "text": res["text"],
            "is_vertical": res["is_vertical"],
            # the detector's box, widened to cover every character it read
            "bbox": union_box([det["bbox"]] + [c["bbox"] for c in chars]),
            "chars": chars,
        })
    return {
        "image": image_name, "width": width, "height": height, "lines": lines,
        "meta": {"source": "prefill", "reviewed": False, "meikiocr_version": __version__},
    }


def dumps(gt):
    """JSON that is easy to edit by hand: every box, and every character entry, on one line."""
    text = json.dumps(gt, ensure_ascii=False, indent=1)
    text = re.sub(r"\[\s*(-?\d+),\s*(-?\d+),\s*(-?\d+),\s*(-?\d+)\s*\]", r"[\1, \2, \3, \4]", text)
    return re.sub(r'\{\s*("char": "(?:[^"\\]|\\.)*"),\s*("bbox": \[[^\]]*\])\s*\}', r"{\1, \2}", text)


def draw(image, gt):
    vis = image.copy()
    for i, line in enumerate(gt["lines"]):
        x1, y1, x2, y2 = line["bbox"]
        colour = (0, 128, 255) if line["is_vertical"] else (0, 200, 0)
        cv2.rectangle(vis, (x1, y1), (x2, y2), colour, 1)
        cv2.putText(vis, str(i), (x1, max(12, y1 - 3)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, colour, 1, cv2.LINE_AA)
    return vis


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("data", type=Path, help="directory of screenshots")
    ap.add_argument("--overwrite", action="store_true", help="replace existing <stem>.json files")
    ap.add_argument("--vis", action="store_true", help="write numbered line boxes to <data>/_vis/<stem>.jpg")
    ap.add_argument("--provider", default=None, help="ONNX Runtime execution provider")
    ap.add_argument("--det-model"); ap.add_argument("--rec-model"); ap.add_argument("--vrec-model")
    ap.add_argument("--also-default", action="store_true",
                    help="also add the lines only the default models find (when --*-model is given)")
    args = ap.parse_args()

    images = sorted(p for p in args.data.iterdir() if p.suffix.lower() in IMAGE_EXTS)
    todo = [p for p in images if args.overwrite or not p.with_suffix(".json").exists()]
    print(f"{len(images)} images, {len(todo)} to label", file=sys.stderr)
    if not todo:
        return

    ocr = MeikiOCR(provider=args.provider, det_model=args.det_model, rec_model=args.rec_model, vrec_model=args.vrec_model)
    default = MeikiOCR(provider=args.provider) if args.also_default else None
    if args.vis:
        (args.data / "_vis").mkdir(exist_ok=True)
    for p in todo:
        image = cv2.imdecode(np.fromfile(str(p), np.uint8), cv2.IMREAD_COLOR)  # non-ASCII paths too
        if image is None:
            print(f"skip {p.name}: can't decode", file=sys.stderr)
            continue
        det_boxes = ocr.run_detection(image)
        results = ocr.run_ocr(image)
        gt = to_ground_truth(p.name, image.shape[1], image.shape[0], results, det_boxes)
        if default is not None:
            extra = to_ground_truth(p.name, image.shape[1], image.shape[0], default.run_ocr(image), default.run_detection(image))
            gt["lines"] = merge_lines(gt["lines"], extra["lines"])
        p.with_suffix(".json").write_text(dumps(gt) + "\n", encoding="utf-8")
        if args.vis:
            cv2.imwrite(str(args.data / "_vis" / (p.stem + ".jpg")), draw(image, gt))
        print(f"{p.name}: {len(gt['lines'])} lines", file=sys.stderr)


if __name__ == "__main__":
    main()
