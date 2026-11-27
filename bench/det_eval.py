# ./bench/det_eval.py
"""Detection-only scores of a detector on a screens set (tools/synth/screens.py output) or a
teacher-pseudo-labeled set (training/pseudo_label.py; predictions inside its "ignore" regions count
neither way): precision / recall / F1 at IoU 0.5, false positives per screen, recall by text size.

    python bench/det_eval.py bench/data/det-val-art --det-model det-seg.onnx
    python bench/det_eval.py training/pseudo/val-steinsgate-t --det-model det-seg.onnx
"""
import argparse, json, sys
from pathlib import Path
import cv2
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent)); sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from metrics import match_boxes
from meikiocr import MeikiOCR

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("data"); ap.add_argument("--det-model"); ap.add_argument("--threshold", type=float, default=0.5)
args = ap.parse_args()
ocr = MeikiOCR(provider="CPUExecutionProvider", det_model=args.det_model)
tp = fp = fn = 0; n = 0; small = [0, 0]
for js in sorted(Path(args.data).glob("*.json")):
    d = json.loads(js.read_text(encoding="utf-8"))
    gt, ignore = d["lines"], d.get("ignore", [])
    path = d.get("image_path") or str(js.with_suffix(".png"))
    pred = ocr.run_detection(cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR), args.threshold)
    inside = lambda b, r: (max(0, min(b[2], r[2]) - max(b[0], r[0])) * max(0, min(b[3], r[3]) - max(b[1], r[1]))
                           > 0.5 * max(1, (b[2] - b[0]) * (b[3] - b[1])))
    pred = [p for p in pred if not any(inside(p["bbox"], r) for r in ignore)]
    m = match_boxes([l["bbox"] for l in gt], [p["bbox"] for p in pred], 0.5)
    tp += len(m); fn += len(gt) - len(m); fp += len(pred) - len(m); n += 1
    for i, l in enumerate(gt):
        if l.get("size", 99) <= 12:
            small[1] += 1; small[0] += i in m
p, r = tp / max(1, tp + fp), tp / max(1, tp + fn)
print(f"P {p:.4f} R {r:.4f} F1 {2*p*r/max(1e-9,p+r):.4f} fp/screen {fp/n:.2f} recall 9-12px {small[0]/max(1,small[1]):.4f} ({n} screens)")
