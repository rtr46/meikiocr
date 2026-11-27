"""Lines kept on unlabeled screenshots by the seg detector at several detection thresholds, and after
dropping lines whose mean character confidence is low (a recognizer-as-verifier filter). Temporary
diagnostic for the real-screenshot domain gap."""
import sys
from pathlib import Path
import cv2, numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from meikiocr import MeikiOCR
seg = MeikiOCR(provider="CPUExecutionProvider", det_model=sys.argv[2], vrec_model=sys.argv[3])
ref = MeikiOCR(provider="CPUExecutionProvider")
print(f"{'image':28s} {'A':>4s} " + " ".join(f"d{t:.1f}" for t in (0.5, 0.6, 0.7, 0.8)) + "  | d0.5+c0.5 d0.5+c0.7 d0.7+c0.7")
for p in sorted(Path(sys.argv[1]).iterdir()):
    if p.suffix.lower() not in {".png", ".jpg", ".jpeg", ".webp"}: continue
    img = cv2.imdecode(np.fromfile(str(p), np.uint8), cv2.IMREAD_COLOR)
    a = sum(1 for r in ref.run_ocr(img) if r["text"])
    boxes = seg.run_detection(img, conf_threshold=0.5)
    res = seg._recognize_boxes(img, boxes, 0.1, 1.0)
    mc = [np.mean([c["conf"] for c in r["chars"]]) if r["chars"] else 0 for r in res]
    by_det = [sum(1 for b, r in zip(boxes, res) if b["conf"] >= t and r["text"]) for t in (0.5, 0.6, 0.7, 0.8)]
    f = lambda dt, ct: sum(1 for b, m in zip(boxes, mc) if b["conf"] >= dt and m >= ct)
    print(f"{p.stem[:28]:28s} {a:4d} " + " ".join(f"{n:4d}" for n in by_det) + f"  | {f(.5,.5):9d} {f(.5,.7):9d} {f(.7,.7):9d}", flush=True)
