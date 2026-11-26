# ./training/pseudo_label.py
"""
Teacher pseudo-labels for unlabeled screenshots (distillation onto real game art).

    python training/pseudo_label.py path/to/screenshots --out training/pseudo/games
    python training/pseudo_label.py shots --out training/pseudo/games --agree-det-model det-seg.onnx

A teacher pipeline (by default the upstream models; --det-model / --rec-model / --vrec-model to
change it) reads every image. A line becomes a label only when the teacher is confident about it:
mean character confidence >= --min-line-conf and none below --min-char-conf. With --agree-*
options, a second pipeline reads the image too and a line is kept only if it finds the same text
in an overlapping box (IoU >= 0.5), which removes most of either teacher's mistakes. Everything the
teacher found but didn't keep goes into "ignore": training masks those regions out instead of
teaching them as either text or background.

Writes <out>/<stem>.json per image (images are referenced, not copied):
    {"image": "x.png", "image_path": "<absolute path>", "width": W, "height": H,
     "lines": [{"text", "is_vertical", "bbox", "chars": [{"char", "bbox", "conf"}]}],
     "ignore": [[x1, y1, x2, y2], ...],
     "meta": {"source": "pseudo", "teacher": {...}, "agree": {...} or null, thresholds}}

Line boxes are the union of the character boxes, the closest thing the teacher gives to the ink box
the synthetic labels use. Train with --pseudo-dir <out> (training/det/train.py, training/rec/train.py).
"""

import argparse
import json
import sys
import unicodedata
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "bench"))

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}


def union_box(boxes):
    return [min(b[0] for b in boxes), min(b[1] for b in boxes), max(b[2] for b in boxes), max(b[3] for b in boxes)]


def _norm(s):
    return unicodedata.normalize("NFKC", s)


def select_lines(results, det_boxes, min_line_conf, min_char_conf, agree=None, iou_threshold=0.5):
    """Splits a teacher's run_ocr results (index-aligned with det_boxes) into (labels, ignore boxes).

    `agree`, when given, is a second teacher's [(text, bbox)]: a confident line is kept only if it has
    the same (NFKC) text in a box with IoU >= iou_threshold there."""
    from metrics import iou
    lines, ignore = [], []
    for res, det in zip(results, det_boxes):
        chars = res["chars"]
        if not chars:
            ignore.append(list(det["bbox"]))
            continue
        box = union_box([c["bbox"] for c in chars])
        confs = [c["conf"] for c in chars]
        ok = sum(confs) / len(confs) >= min_line_conf and min(confs) >= min_char_conf
        if ok and agree is not None:
            ok = any(_norm(t) == _norm(res["text"]) and iou(box, b) >= iou_threshold for t, b in agree)
        if ok:
            lines.append({"text": res["text"], "is_vertical": res["is_vertical"], "bbox": box,
                          "chars": [{"char": c["char"], "bbox": c["bbox"], "conf": round(c["conf"], 4)} for c in chars]})
        else:
            ignore.append(union_box([det["bbox"], box]))
    return lines, ignore


def load_pseudo(directory):
    """[{'image_path', 'width', 'height', 'lines', 'ignore'}] from a pseudo_label.py output folder."""
    out = []
    for js in sorted(Path(directory).glob("*.json")):
        d = json.loads(js.read_text(encoding="utf-8"))
        if Path(d["image_path"]).exists():
            out.append(d)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("images", type=Path, help="folder of screenshots (searched recursively)")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--det-model"); ap.add_argument("--rec-model"); ap.add_argument("--vrec-model")
    ap.add_argument("--agree-det-model"); ap.add_argument("--agree-rec-model"); ap.add_argument("--agree-vrec-model")
    ap.add_argument("--min-line-conf", type=float, default=0.7)
    ap.add_argument("--min-char-conf", type=float, default=0.4)
    ap.add_argument("--provider", default=None)
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    from meikiocr import MeikiOCR
    teacher_cfg = {"det_model": args.det_model, "rec_model": args.rec_model, "vrec_model": args.vrec_model}
    teacher = MeikiOCR(provider=args.provider, **teacher_cfg)
    agree_cfg = {"det_model": args.agree_det_model, "rec_model": args.agree_rec_model, "vrec_model": args.agree_vrec_model}
    second = MeikiOCR(provider=args.provider, **agree_cfg) if any(agree_cfg.values()) else None

    args.out.mkdir(parents=True, exist_ok=True)
    paths = sorted(p for p in args.images.rglob("*") if p.suffix.lower() in IMAGE_EXTS)
    n_lines = n_ignored = 0
    for k, path in enumerate(paths):
        dst = args.out / f"{path.stem}.json"
        if dst.exists() and not args.overwrite:
            continue
        image = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if image is None:
            print(f"skipping unreadable {path}", file=sys.stderr)
            continue
        det = teacher.run_detection(image)
        results = teacher._recognize_boxes(image, det, 0.1, 1.0)
        agree = None
        if second is not None:
            d2 = second.run_detection(image)
            r2 = second._recognize_boxes(image, d2, 0.1, 1.0)
            agree = [(r["text"], union_box([c["bbox"] for c in r["chars"]])) for r in r2 if r["chars"]]
        lines, ignore = select_lines(results, det, args.min_line_conf, args.min_char_conf, agree)
        n_lines += len(lines); n_ignored += len(ignore)
        h, w = image.shape[:2]
        dst.write_text(json.dumps({
            "image": path.name, "image_path": str(path.resolve()), "width": w, "height": h,
            "lines": lines, "ignore": ignore,
            "meta": {"source": "pseudo", "teacher": {k: v for k, v in teacher_cfg.items() if v},
                     "agree": {k: v for k, v in agree_cfg.items() if v} if second else None,
                     "min_line_conf": args.min_line_conf, "min_char_conf": args.min_char_conf},
        }, ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"[{k + 1}/{len(paths)}] {path.name}: {len(lines)} lines kept, {len(ignore)} ignored", flush=True)
    print(f"done: {n_lines} lines kept, {n_ignored} ignored, in {args.out}")


if __name__ == "__main__":
    main()
