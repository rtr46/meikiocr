# ./bench/det_eval.py
"""
Detection-only scores for a detector: line boxes matched at IoU 0.5 (precision / recall / F1), false
boxes per screen, and recall of 9-12 px lines.

    python bench/det_eval.py bench/data/det-val-art --det-model det-seg.onnx
    python bench/det_eval.py training/pseudo/val-steinsgate-tt --det-model det-seg.onnx

The data is a folder of <stem>.json labels: synthetic screens from tools/synth/screens.py (the image is
<stem>.png beside them), or teacher pseudo-labels from training/pseudo_label.py (they name their image
in "image_path", and a prediction inside one of their "ignore" regions counts neither way). Without
--det-model the default (upstream D-FINE) detector is scored. Pseudo-labels have no text size, so their
small-text recall is n/a. See docs/benchmark.md.
"""

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))

from metrics import drop_ignored, match_boxes  # noqa: E402

SMALL = 12  # px: "small" is 9-12 px text, the size the detectors miss most


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("data", type=Path)
    ap.add_argument("--det-model", help="ONNX detector (default: the upstream one)")
    ap.add_argument("--threshold", type=float, default=None, help="detection confidence threshold (default: the detector's own)")
    args = ap.parse_args()

    from meikiocr import MeikiOCR
    ocr = MeikiOCR(provider="CPUExecutionProvider", det_model=args.det_model)
    tp = fp = fn = screens = small_found = small_total = 0
    for js in sorted(args.data.glob("*.json")):
        d = json.loads(js.read_text(encoding="utf-8"))
        path = d.get("image_path") or js.with_suffix(".png")
        image = cv2.imdecode(np.fromfile(str(path), np.uint8), cv2.IMREAD_COLOR)  # non-ASCII paths
        pred = drop_ignored(ocr.run_detection(image, args.threshold), d.get("ignore", []))
        gt = d["lines"]
        matched = match_boxes([l["bbox"] for l in gt], [p["bbox"] for p in pred], 0.5)
        tp, fn, fp, screens = tp + len(matched), fn + len(gt) - len(matched), fp + len(pred) - len(matched), screens + 1
        for i, l in enumerate(gt):
            if "size" in l and l["size"] <= SMALL:
                small_total += 1
                small_found += i in matched
    p, r = tp / max(1, tp + fp), tp / max(1, tp + fn)
    small = f"{small_found / small_total:.4f}" if small_total else "n/a"
    print(f"P {p:.4f} R {r:.4f} F1 {2 * p * r / max(1e-9, p + r):.4f} fp/screen {fp / max(1, screens):.2f} "
          f"recall 9-{SMALL}px {small} ({screens} screens)")


if __name__ == "__main__":
    main()
