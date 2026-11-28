# ./training/det/diagnostics.py
"""Detector validation breakdown and prediction previews (numpy/cv2 only, no torch).

analyze() counts one val image's hits and misses by text size and orientation; ValStats sums them
and summarize() turns the sums into the val record's metrics. render_preview() draws what the model
sees: ground truth (green when found, red when missed), false positives (orange), regions the labels
don't judge (grey) and the probability map as a heatmap beside the image. pick_real_previews() chooses
the real screenshots previewed at each validation.
"""

import re
from pathlib import Path

import cv2
import numpy as np

# (name, min px, max px) on the line's font size (ground truth) or box thickness (predictions)
SIZE_BUCKETS = (("small", 0, 16), ("medium", 16, 24), ("large", 24, 10**9))

GREEN, RED, ORANGE, GREY = (60, 200, 60), (40, 40, 230), (0, 150, 255), (160, 160, 160)  # BGR


def size_bucket(px):
    return next(n for n, lo, hi in SIZE_BUCKETS if lo <= px < hi)


def analyze(lines, pred, matched):
    """One image: lines are GT dicts (bbox, size, is_vertical), pred [{'bbox'}], matched {gt_i: pred_i}."""
    hit_pred = set(matched.values())
    out = {"tp": len(matched), "fn": len(lines) - len(matched), "fp": len(pred) - len(hit_pred),
           "gt_size": {n: [0, 0] for n, _, _ in SIZE_BUCKETS},
           "gt_orient": {"horizontal": [0, 0], "vertical": [0, 0]},
           "pred_size": {n: [0, 0] for n, _, _ in SIZE_BUCKETS}}
    for gi, line in enumerate(lines):
        hit = gi in matched
        for key, name in (("gt_size", size_bucket(line["size"])),
                          ("gt_orient", "vertical" if line.get("is_vertical") else "horizontal")):
            out[key][name][0] += hit
            out[key][name][1] += 1
    for pi, p in enumerate(pred):
        x1, y1, x2, y2 = p["bbox"]
        b = out["pred_size"][size_bucket(min(x2 - x1, y2 - y1))]
        b[0] += pi in hit_pred
        b[1] += 1
    n_pred, n_gt = len(pred), len(lines)
    p = out["tp"] / n_pred if n_pred else 1.0
    r = out["tp"] / n_gt if n_gt else 1.0
    out["f1"] = 2 * p * r / (p + r) if p + r else 0.0
    return out


class ValStats:
    """Sums analyze() results over a val set and remembers each image's F1."""

    def __init__(self):
        self.tp = self.fn = self.fp = 0
        self.buckets = {}
        self.per_image = []  # (f1, name, tp, fn, fp)

    def add(self, name, a):
        self.tp, self.fn, self.fp = self.tp + a["tp"], self.fn + a["fn"], self.fp + a["fp"]
        for key in ("gt_size", "gt_orient", "pred_size"):
            for k, (hit, n) in a[key].items():
                acc = self.buckets.setdefault((key, k), [0, 0])
                acc[0] += hit
                acc[1] += n
        self.per_image.append((a["f1"], name, a["tp"], a["fn"], a["fp"]))

    def summarize(self, worst=5):
        n_pred, n_gt = self.tp + self.fp, self.tp + self.fn
        p, r = self.tp / max(1, n_pred), self.tp / max(1, n_gt)
        out = {"precision": p, "recall": r, "f1": 2 * p * r / max(1e-9, p + r)}

        def ratio(key, k):
            hit, n = self.buckets.get((key, k), (0, 0))
            return hit / n if n else None

        for n, _, _ in SIZE_BUCKETS:
            out[f"recall_{n}"] = ratio("gt_size", n)
        for n, _, _ in SIZE_BUCKETS:
            out[f"precision_{n}"] = ratio("pred_size", n)
        out["recall_horizontal"] = ratio("gt_orient", "horizontal")
        out["recall_vertical"] = ratio("gt_orient", "vertical")
        out = {k: v for k, v in out.items() if v is not None}
        out["fn"], out["fp"] = self.fn, self.fp
        out["worst"] = [{"image": name, "f1": round(f1, 4), "tp": tp, "fn": fn, "fp": fp}
                        for f1, name, tp, fn, fp in sorted(self.per_image)[:worst]]
        return out


def pick_preview_items(items, n=4):
    """Fixed val images to preview at every validation: the most small-text, vertical, large-text and
    dense screens, then the rest in order. items are (path, lines)."""
    return sorted(preview_order(items)[:n]) if n > 0 else []


def preview_order(items):
    """Indices of items, most small-text, vertical, large-text and dense screen first, then the rest in order."""
    keys = [lambda ls: sum(size_bucket(l["size"]) == "small" for l in ls),
            lambda ls: sum(bool(l.get("is_vertical")) for l in ls),
            lambda ls: sum(size_bucket(l["size"]) == "large" for l in ls),
            len]
    chosen = []
    for key in keys:
        for i in sorted(range(len(items)), key=lambda i: -key(items[i][1])):
            if i not in chosen:
                chosen.append(i)
                break
    return chosen + [i for i in range(len(items)) if i not in chosen]


def real_preview_order(items):
    """Indices of real screenshots: the densest screen of each source in turn, then each source's next
    densest. A source is the file name's leading letters (ff-000015 -> ff, zelda-002142 -> zelda), so a
    set of several games shows each of them before repeating one. (preview_order's text-size keys don't
    suit real frames: at full resolution nearly every line counts as large, so they all tie.)"""
    groups = {}
    for i, item in enumerate(items):
        groups.setdefault(re.match(r"[A-Za-z]*", Path(str(item[0])).stem).group().lower(), []).append(i)
    queues = [sorted(g, key=lambda i: (-len(items[i][1]), Path(str(items[i][0])).stem)) for _, g in sorted(groups.items())]
    out = []
    while any(queues):
        out += [q.pop(0) for q in queues if q]
    return out


def pick_real_previews(sets, n):
    """Real screenshots to preview at every validation: n items taken in turn from each set (sets are
    [(name, items)], items as load_val gives them), each set in real_preview_order (the densest screen of
    each source first). Returns [(set name, item)]."""
    queues = [(name, [items[i] for i in real_preview_order(items)]) for name, items in sets if items]
    out = []
    while len(out) < n and any(q for _, q in queues):
        for name, q in queues:
            if q and len(out) < n:
                out.append((name, q.pop(0)))
    return out


def render_preview(image, prob, lines, pred, matched, label="", max_width=1920, ignore=()):
    """Side-by-side BGR image: boxes on the screen (left) and the probability heatmap (right)."""
    h, w = image.shape[:2]
    left = image.copy()
    t = max(1, round(max(h, w) / 1000))
    hit_pred = set(matched.values())
    for x1, y1, x2, y2 in ignore:
        cv2.rectangle(left, (int(x1), int(y1)), (int(x2), int(y2)), GREY, t)
    for gi, line in enumerate(lines):
        x1, y1, x2, y2 = (int(round(v)) for v in line["bbox"])
        cv2.rectangle(left, (x1, y1), (x2, y2), GREEN if gi in matched else RED, t + (gi not in matched))
    for pi, p in enumerate(pred):
        if pi not in hit_pred:
            x1, y1, x2, y2 = (int(round(v)) for v in p["bbox"])
            cv2.rectangle(left, (x1, y1), (x2, y2), ORANGE, t + 1)

    heat = cv2.resize((np.clip(prob, 0, 1) * 255).astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST)
    heat = cv2.applyColorMap(heat, cv2.COLORMAP_INFERNO)
    gray = cv2.cvtColor(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR)
    right = cv2.addWeighted(gray, 0.35, heat, 0.65, 0)

    gap = np.full((h, max(4, w // 200), 3), 255, np.uint8)
    out = np.hstack([left, gap, right])
    if out.shape[1] > max_width:
        s = max_width / out.shape[1]
        out = cv2.resize(out, (max_width, max(1, round(out.shape[0] * s))), interpolation=cv2.INTER_AREA)
    if label:
        bar = np.full((28, out.shape[1], 3), 32, np.uint8)
        cv2.putText(bar, label, (8, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (240, 240, 240), 1, cv2.LINE_AA)
        out = np.vstack([bar, out])
    return out
