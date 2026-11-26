# ./bench/cursor_eval.py
"""
Pop-up dictionary reads: OCR a window of native pixels around the cursor instead of the whole screen.

For every ground-truth line, the "cursor" is the line's centre. A window of
--window W H pixels (clamped to the image) is cropped around it and read by the
engine; the line is then scored against what the window read (matched at IoU >=
0.5, as in evaluate.py). With --full, the same lines are scored from one read of
the whole screen instead, for comparison. Only lines that fit inside the window
are scored, so both modes score the same lines.

Usage:
    python bench/cursor_eval.py --data bench/data/synth-v2 --hotaru http://127.0.0.1:7373 --window 960 544
    python bench/cursor_eval.py --data bench/data/synth-v2 --hotaru http://127.0.0.1:7373 --window 960 544 --full

A 960x544 window is exactly the detector's input, so nothing is shrunk before
detection; small text keeps its size.
"""

import argparse
import json
import sys
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from engines import HotaruEngine, PythonEngine  # noqa: E402
from evaluate import SIZE_BUCKETS, line_size, load_dataset, normalize_text, size_bucket  # noqa: E402
from metrics import edit_distance, match_boxes, percentile  # noqa: E402


def window_around(cx, cy, ww, wh, w, h):
    x1 = int(min(max(0, cx - ww / 2), max(0, w - ww)))
    y1 = int(min(max(0, cy - wh / 2), max(0, h - wh)))
    return x1, y1, min(w, x1 + ww), min(h, y1 + wh)


def inside(b, win):
    return b[0] >= win[0] and b[1] >= win[1] and b[2] <= win[2] and b[3] <= win[3]


def score_line(line, results, det_boxes, offset):
    ox, oy = offset
    boxes = [[b["bbox"][0] + ox, b["bbox"][1] + oy, b["bbox"][2] + ox, b["bbox"][3] + oy] for b in det_boxes]
    m = match_boxes([line["bbox"]], boxes, 0.5)
    gt = normalize_text(line["text"])
    if 0 not in m:
        return len(gt), False
    return edit_distance(gt, normalize_text(results[m[0]]["text"])), True


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True)
    ap.add_argument("--hotaru", metavar="URL")
    ap.add_argument("--provider")
    ap.add_argument("--window", type=int, nargs=2, default=[960, 544], metavar=("W", "H"))
    ap.add_argument("--full", action="store_true", help="Score the same lines from whole-screen reads")
    ap.add_argument("--gray", action="store_true")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--out")
    args = ap.parse_args()

    engine = HotaruEngine(args.hotaru) if args.hotaru else PythonEngine(args.provider)
    items = load_dataset(args.data)[: args.limit]
    ww, wh = args.window
    chars = {b[0]: 0 for b in SIZE_BUCKETS}
    errors = {b[0]: 0 for b in SIZE_BUCKETS}
    missed = {b[0]: 0 for b in SIZE_BUCKETS}
    lines_n = {b[0]: 0 for b in SIZE_BUCKETS}
    latencies, skipped = [], 0
    engine.run(cv2.imread(str(items[0][0])))  # warm-up

    for path, gt in items:
        image = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if args.gray:
            image = cv2.cvtColor(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR)
        h, w = image.shape[:2]
        full = None
        for line in gt["lines"]:
            x1, y1, x2, y2 = line["bbox"]
            win = window_around((x1 + x2) / 2, (y1 + y2) / 2, ww, wh, w, h)
            if not inside(line["bbox"], win):
                skipped += 1
                continue
            if args.full:
                if full is None:
                    full = engine.run(image)
                    latencies.append(full[2])
                results, det, offset = full[0], full[1], (0, 0)
            else:
                results, det, ms = engine.run(image[win[1]:win[3], win[0]:win[2]])
                latencies.append(ms)
                offset = (win[0], win[1])
            err, found = score_line(line, results, det, offset)
            b = size_bucket(line_size(line))
            chars[b] += len(line["text"])
            errors[b] += err
            missed[b] += not found
            lines_n[b] += 1

    summary = {"mode": "full screen" if args.full else f"window {ww}x{wh}", "lines_skipped_too_big": skipped}
    for b in chars:
        summary[f"cer_{b}"] = errors[b] / chars[b] if chars[b] else None
        summary[f"undetected_{b}"] = missed[b] / lines_n[b] if lines_n[b] else None
        summary[f"lines_{b}"] = lines_n[b]
    summary["cer_all"] = sum(errors.values()) / max(1, sum(chars.values()))
    summary["latency_ms_p50"] = percentile(latencies, 50)
    summary["latency_ms_p95"] = percentile(latencies, 95)
    for k, v in summary.items():
        print(f"{k:<24}{v:.4f}" if isinstance(v, float) else f"{k:<24}{v}")
    if args.out:
        Path(args.out).write_text(json.dumps({"summary": summary, "engine": engine.describe}, ensure_ascii=False,
                                             indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
