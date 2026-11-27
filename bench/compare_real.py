# ./bench/compare_real.py
"""
Side-by-side check of two pipelines on unlabeled screenshots: draws each one's line boxes and writes
their text, for eyeballing false detections, misses and misreadings where there's no ground truth.

    python bench/compare_real.py bench/data/real-japanese-screenshots --out bench/data/real-japanese-screenshots/_compare \
        --b-det-model det-seg.onnx --b-vrec-model vrec.onnx

Writes <out>/<stem>.jpg (left: A, right: B; red = horizontal line, blue = vertical column) and
<out>/report.md with both readings of every image.
"""

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from meikiocr import MeikiOCR  # noqa: E402

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}


def draw(image, results, boxes, label):
    vis = image.copy()
    for r, b in zip(results, boxes):
        if not r["text"]:
            continue
        x1, y1, x2, y2 = b["bbox"]
        color = (255, 128, 0) if r["is_vertical"] else (0, 0, 255)
        cv2.rectangle(vis, (x1, y1), (x2, y2), color, max(1, image.shape[1] // 800))
    scale = max(0.6, image.shape[1] / 1400)
    cv2.putText(vis, label, (10, int(30 * scale)), cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), int(4 * scale))
    cv2.putText(vis, label, (10, int(30 * scale)), cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 255, 255), int(2 * scale))
    return vis


def read(ocr, image):
    boxes = ocr.run_detection(image)
    return ocr._recognize_boxes(image, boxes, 0.1, 1.0), boxes


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("images", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    for side in ("a", "b"):
        for m in ("det", "rec", "vrec"):
            ap.add_argument(f"--{side}-{m}-model")
    ap.add_argument("--provider", default="CPUExecutionProvider")
    args = ap.parse_args()

    cfg = lambda side: {f"{m}_model": getattr(args, f"{side}_{m}_model") for m in ("det", "rec", "vrec")}
    a, b = MeikiOCR(provider=args.provider, **cfg("a")), MeikiOCR(provider=args.provider, **cfg("b"))
    args.out.mkdir(parents=True, exist_ok=True)
    report = ["# Side-by-side readings", "",
              f"A: {({k: v for k, v in cfg('a').items() if v}) or 'default models'}  ",
              f"B: {({k: v for k, v in cfg('b').items() if v}) or 'default models'}", ""]
    for path in sorted(p for p in args.images.iterdir() if p.suffix.lower() in IMAGE_EXTS):
        data = np.fromfile(str(path), np.uint8)  # handles non-ASCII paths on Windows
        image = cv2.imdecode(data, cv2.IMREAD_COLOR)
        if image is None:
            print(f"skipping unreadable {path.name}")
            continue
        ra, ba = read(a, image)
        rb, bb = read(b, image)
        side = np.concatenate([draw(image, ra, ba, "A"), np.full((image.shape[0], 8, 3), 255, np.uint8),
                               draw(image, rb, bb, "B")], axis=1)
        if side.shape[1] > 3200:
            side = cv2.resize(side, None, fx=3200 / side.shape[1], fy=3200 / side.shape[1], interpolation=cv2.INTER_AREA)
        cv2.imencode(".jpg", side, [cv2.IMWRITE_JPEG_QUALITY, 88])[1].tofile(str(args.out / f"{path.stem}.jpg"))
        la = [("|" if r["is_vertical"] else "-") + " " + r["text"] for r in ra if r["text"]]
        lb = [("|" if r["is_vertical"] else "-") + " " + r["text"] for r in rb if r["text"]]
        report += [f"## {path.name} ({image.shape[1]}x{image.shape[0]})", "",
                   f"**A** ({len(la)} lines)", "", "```", *la, "```", "",
                   f"**B** ({len(lb)} lines)", "", "```", *lb, "```", ""]
        print(f"{path.name}: A {len(la)} lines, B {len(lb)} lines", flush=True)
    (args.out / "report.md").write_text("\n".join(report), encoding="utf-8")


if __name__ == "__main__":
    main()
