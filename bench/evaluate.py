# ./bench/evaluate.py
"""
Score meikiocr against a ground-truth dataset (e.g. from tools/synth/generate.py).

Usage:
    python bench/evaluate.py --data bench/data/synth --out bench/results/baseline.json
    python bench/evaluate.py --data bench/data/synth --compare bench/results/baseline.json
    python bench/evaluate.py --data bench/data/synth --hotaru http://127.0.0.1:7373 --gray

Each image in --data needs a sibling <stem>.json in the ground-truth schema
documented in tools/synth/generate.py (only "lines[].text", "lines[].bbox" and
"lines[].is_vertical" are required, so hand-labeled real screenshots work too).
An optional "ignore": [[x1, y1, x2, y2], ...] lists regions the labels don't
judge: a predicted line mostly inside one is left out of the scores.

Metrics (see docs/benchmark.md):
    det_precision / det_recall / det_f1   line boxes matched at IoU >= --iou
    line_cer_small / _medium / _large     the same by text size: <16, 16-24, >=24 px
    det_recall_small / _medium / _large   fraction of GT lines of that size matched by a box
    line_cer (+ _horizontal / _vertical)  char errors / GT chars over GT lines;
                                          unmatched GT lines count as all-deleted,
                                          unmatched predicted lines as all-inserted
    line_exact                            fraction of GT lines recognized exactly
    page_cer                              CER of all lines concatenated in output
                                          order (sensitive to reading order)
    orientation_acc                       is_vertical agreement on matched lines
    latency_ms_p50 / _p95                 time of one OCR call (see engines.py)

--hotaru URL scores a running Hotaru server instead of this repo's package
(docs/benchmark.md has the scratch-server recipe). --gray converts every image
to gray first, which is what Hotaru's Desktop mode feeds its engine.

Text is NFKC-normalized on both sides before comparison by default (the model
emits half-width "?" / "50" where games often use full-width), so width
variants don't count as errors. Pass --no-normalize to score raw strings.
"""

import argparse
import datetime
import json
import os
import subprocess
import sys
import unicodedata
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from engines import HotaruEngine, PythonEngine  # noqa: E402
from metrics import edit_distance, inside, match_boxes, percentile  # noqa: E402
from meikiocr import __version__  # noqa: E402

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}

# Summary keys where lower is better (used to colour --compare output).
LOWER_IS_BETTER = {"line_cer", "line_cer_horizontal", "line_cer_vertical", "page_cer",
                   "line_cer_small", "line_cer_medium", "line_cer_large",
                   "latency_ms_p50", "latency_ms_p95", "latency_ms_mean"}


def git_commit():
    try:
        out = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True,
                             cwd=Path(__file__).resolve().parent.parent)
        dirty = subprocess.run(["git", "status", "--porcelain", "--", "meikiocr"], capture_output=True, text=True,
                               cwd=Path(__file__).resolve().parent.parent)
        return out.stdout.strip() + ("-dirty" if dirty.stdout.strip() else "")
    except OSError:
        return None


def display_path(path):
    """Repo-relative path when possible, so committed reports don't leak local directories."""
    root = Path(__file__).resolve().parent.parent
    try:
        return Path(path).resolve().relative_to(root).as_posix()
    except ValueError:
        return Path(path).name


def load_dataset(data_dir):
    items = []
    for p in sorted(Path(data_dir).iterdir()):
        if p.suffix.lower() in IMAGE_EXTS:
            gt_path = p.with_suffix(".json")
            if gt_path.exists():
                with open(gt_path, encoding="utf-8") as f:
                    items.append((p, json.load(f)))
    return items


def unreviewed(items):
    """Names of images whose labels were pre-filled (tools/label/prefill.py) and not yet checked by hand."""
    return [str(getattr(p, "name", p)) for p, gt in items if gt.get("meta", {}).get("reviewed") is False]


def normalize_text(text):
    return unicodedata.normalize("NFKC", text)


# Text-size buckets (px): small text is the hardest case and the main target.
SIZE_BUCKETS = (("small", 0, 16), ("medium", 16, 24), ("large", 24, 10**9))


def line_size(line):
    """A GT line's text size in pixels: its recorded "size", else the largest char box across the line (hand-labeled data)."""
    if "size" in line:
        return line["size"]
    chars = line.get("chars") or []
    if not chars:
        x1, y1, x2, y2 = line["bbox"]
        return (x2 - x1) if line["is_vertical"] else (y2 - y1)
    i = 0 if line["is_vertical"] else 1  # across the line: width of a column, height of a row
    return max(c["bbox"][i + 2] - c["bbox"][i] for c in chars)


def size_bucket(size):
    return next(name for name, lo, hi in SIZE_BUCKETS if lo <= size < hi)


def gt_read_boxes(gt, pad=0.1):
    """The labelled line boxes, widened as the segmentation detector boxes lines (pad x the line's thickness on every
    side, as training/rec validates), for --gt-boxes: the recognizers read them with no detector involved."""
    out = []
    for l in gt["lines"]:
        x1, y1, x2, y2 = l["bbox"]
        d = pad * ((x2 - x1) if l.get("is_vertical") else (y2 - y1))
        out.append([max(0, int(round(x1 - d))), max(0, int(round(y1 - d))),
                    min(gt["width"], int(round(x2 + d))), min(gt["height"], int(round(y2 + d)))])
    return out


def evaluate_image(gt, results, det_boxes, iou_threshold, normalize=True):
    # gt["ignore"]: regions the labels don't judge (an uploader's watermark, say); a predicted line mostly inside one
    # is dropped, so it's neither a hit nor a false line
    ignore = gt.get("ignore") or []
    if ignore:
        keep = [i for i, b in enumerate(det_boxes) if not any(inside(b["bbox"], r) > 0.5 for r in ignore)]
        results, det_boxes = [results[i] for i in keep], [det_boxes[i] for i in keep]
    norm = normalize_text if normalize else (lambda t: t)
    gt_lines = [dict(l, text=norm(l["text"])) for l in gt["lines"]]
    results = [dict(r, text=norm(r["text"])) for r in results]
    pred_boxes = [b["bbox"] for b in det_boxes]
    matched = match_boxes([l["bbox"] for l in gt_lines], pred_boxes, iou_threshold)
    matched_preds = set(matched.values())

    stats = {"gt_lines": len(gt_lines), "pred_lines": len(pred_boxes), "matched": len(matched),
             "chars": {"h": 0, "v": 0}, "errors": {"h": 0, "v": 0}, "exact": 0,
             "size_chars": {b[0]: 0 for b in SIZE_BUCKETS}, "size_errors": {b[0]: 0 for b in SIZE_BUCKETS},
             "orient_ok": 0, "fp_chars": 0, "lines": []}

    for gi, line in enumerate(gt_lines):
        key = "v" if line["is_vertical"] else "h"
        if gi in matched:
            pred = results[matched[gi]]
            err = edit_distance(line["text"], pred["text"])
            stats["exact"] += int(err == 0)
            stats["orient_ok"] += int(pred["is_vertical"] == line["is_vertical"])
            pred_text = pred["text"]
        else:
            err = len(line["text"])
            pred_text = None
        stats["chars"][key] += len(line["text"])
        stats["errors"][key] += err
        size = line_size(line)
        stats["size_chars"][size_bucket(size)] += len(line["text"])
        stats["size_errors"][size_bucket(size)] += err
        stats["lines"].append({"gt": line["text"], "pred": pred_text, "errors": err,
                               "is_vertical": line["is_vertical"], "size": size, "matched": gi in matched})

    for pi, r in enumerate(results):
        if pi not in matched_preds:
            stats["fp_chars"] += len(r["text"])

    gt_page = "".join(l["text"] for l in gt_lines)
    pred_page = "".join(r["text"] for r in results)
    stats["page_chars"] = len(gt_page)
    stats["page_errors"] = edit_distance(gt_page, pred_page)
    return stats


def summarize(per_image, latencies):
    tot = lambda k: sum(s[k] for s in per_image)  # noqa: E731
    gt_lines, pred_lines, matched = tot("gt_lines"), tot("pred_lines"), tot("matched")
    ch = {k: sum(s["chars"][k] for s in per_image) for k in ("h", "v")}
    er = {k: sum(s["errors"][k] for s in per_image) for k in ("h", "v")}
    fp_chars = tot("fp_chars")
    total_chars = ch["h"] + ch["v"]

    p = matched / pred_lines if pred_lines else 0.0
    r = matched / gt_lines if gt_lines else 0.0
    div = lambda a, b: (a / b) if b else None  # noqa: E731
    return {
        "images": len(per_image),
        "gt_lines": gt_lines,
        "gt_lines_vertical": sum(1 for s in per_image for l in s["lines"] if l["is_vertical"]),
        "det_precision": p,
        "det_recall": r,
        "det_f1": div(2 * p * r, p + r),
        "line_cer": div(er["h"] + er["v"] + fp_chars, total_chars),
        "line_cer_horizontal": div(er["h"], ch["h"]),
        "line_cer_vertical": div(er["v"], ch["v"]),
        **{f"line_cer_{name}": div(sum(s["size_errors"][name] for s in per_image),
                                   sum(s["size_chars"][name] for s in per_image))
           for name, _, _ in SIZE_BUCKETS},
        **{f"det_recall_{name}": div(sum(1 for s in per_image for l in s["lines"]
                                         if l["matched"] and size_bucket(l["size"]) == name),
                                     sum(1 for s in per_image for l in s["lines"] if size_bucket(l["size"]) == name))
           for name, _, _ in SIZE_BUCKETS},
        "line_exact": div(tot("exact"), gt_lines),
        "page_cer": div(tot("page_errors"), tot("page_chars")),
        "orientation_acc": div(tot("orient_ok"), matched),
        "latency_ms_mean": div(sum(latencies), len(latencies)),
        "latency_ms_p50": percentile(latencies, 50),
        "latency_ms_p95": percentile(latencies, 95),
    }


def print_summary(summary, baseline=None):
    print(f"{'metric':<22}{'value':>12}" + (f"{'baseline':>12}{'delta':>12}" if baseline else ""))
    for k, v in summary.items():
        fmt = (lambda x: "-" if x is None else (f"{x:.4f}" if isinstance(x, float) else str(x)))
        line = f"{k:<22}{fmt(v):>12}"
        if baseline is not None:
            b = baseline.get(k)
            line += f"{fmt(b):>12}"
            if isinstance(v, (int, float)) and isinstance(b, (int, float)) and k != "images":
                d = v - b
                better = (d < 0) if k in LOWER_IS_BETTER else (d > 0)
                mark = "" if abs(d) < 1e-9 else (" +" if better else " -")
                line += f"{d:>+12.4f}{mark}"
        print(line)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True, help="Directory of images + ground-truth JSON")
    ap.add_argument("--out", help="Write the full JSON report here")
    ap.add_argument("--compare", help="Baseline report JSON to diff the summary against")
    ap.add_argument("--hotaru", metavar="URL", help="Score a running Hotaru server (e.g. http://127.0.0.1:7373)")
    ap.add_argument("--gray", action="store_true", help="Convert images to gray before OCR (Hotaru Desktop mode)")
    ap.add_argument("--provider", default=None, help="e.g. CPUExecutionProvider / CUDAExecutionProvider")
    ap.add_argument("--det-model", default=None, help="local detector ONNX file instead of the Hugging Face one")
    ap.add_argument("--rec-model", default=None, help="local horizontal recognizer ONNX file")
    ap.add_argument("--vrec-model", default=None, help="local vertical recognizer ONNX file")
    ap.add_argument("--det-threshold", type=float, default=None, help="default: the detector's own (0.5, segmentation 0.7)")
    ap.add_argument("--rec-threshold", type=float, default=0.1)
    ap.add_argument("--punct-factor", type=float, default=1.0)
    ap.add_argument("--iou", type=float, default=0.5, help="IoU threshold for line matching")
    ap.add_argument("--gt-boxes", action="store_true",
                    help="read the labelled line boxes instead of detecting: scores the recognizers alone")
    ap.add_argument("--no-normalize", action="store_true", help="Don't NFKC-normalize text before scoring")
    ap.add_argument("--dump-predictions", help="Also write the raw OCR output per image to this JSON file")
    ap.add_argument("--limit", type=int, default=None, help="Only use the first N images")
    ap.add_argument("--warmup", type=int, default=3)
    args = ap.parse_args()

    items = load_dataset(args.data)[: args.limit]
    if not items:
        sys.exit(f"error: no images with ground truth found in {args.data}")
    pending = unreviewed(items)
    if pending:
        print(f"warning: {len(pending)} label file(s) are pre-filled and not reviewed yet "
              f"(meta.reviewed is false), e.g. {', '.join(pending[:3])}", file=sys.stderr)

    if args.gt_boxes and args.hotaru:
        ap.error("--gt-boxes needs the Python engine (Hotaru only takes whole images)")
    if args.hotaru:
        engine = HotaruEngine(args.hotaru)
    else:
        models = {"det_model": args.det_model, "rec_model": args.rec_model, "vrec_model": args.vrec_model}
        engine = PythonEngine(args.provider, args.det_threshold, args.rec_threshold, args.punct_factor,
                              {k: v for k, v in models.items() if v})

    def load(path):
        image = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if args.gray:
            image = cv2.cvtColor(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR)
        return image

    first = load(items[0][0])
    for _ in range(args.warmup):
        engine.run(first)

    per_image, latencies, predictions = [], [], {}
    for path, gt in items:
        image = load(path)
        results, det_boxes, ms = engine.read(image, gt_read_boxes(gt)) if args.gt_boxes else engine.run(image)
        latencies.append(ms)
        if args.dump_predictions:
            predictions[path.name] = results
        stats = evaluate_image(gt, results, det_boxes, args.iou, normalize=not args.no_normalize)
        stats["image"] = path.name
        stats["latency_ms"] = latencies[-1]
        per_image.append(stats)

    summary = summarize(per_image, latencies)
    report = {
        "meta": {
            "date": datetime.datetime.now().isoformat(timespec="seconds"),
            "meikiocr_version": __version__,
            "git_commit": git_commit(),
            **engine.describe,
            "data": display_path(args.data),
            "params": {"det_threshold": args.det_threshold, "rec_threshold": args.rec_threshold,
                       "punct_conf_factor": args.punct_factor, "iou": args.iou, "gray": args.gray,
                       "normalize": "none" if args.no_normalize else "NFKC"},
        },
        "summary": summary,
        "per_image": per_image,
    }

    baseline = None
    if args.compare:
        with open(args.compare, encoding="utf-8") as f:
            baseline = json.load(f)["summary"]
    print_summary(summary, baseline)

    if args.dump_predictions:
        with open(args.dump_predictions, "w", encoding="utf-8") as f:
            json.dump(predictions, f, ensure_ascii=False)

    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(report, f, ensure_ascii=False, indent=1)
        print(f"\nreport written to {args.out}")


if __name__ == "__main__":
    main()
