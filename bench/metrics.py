# ./bench/metrics.py
"""Pure metric helpers for the meikiocr benchmark (no model or I/O dependencies)."""


def edit_distance(a, b):
    """Levenshtein distance between two sequences."""
    if len(a) < len(b):
        a, b = b, a
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def iou(a, b):
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    if inter == 0:
        return 0.0
    area_a = (a[2] - a[0]) * (a[3] - a[1])
    area_b = (b[2] - b[0]) * (b[3] - b[1])
    return inter / (area_a + area_b - inter)


def inside(a, b):
    """Share of box a's area that lies inside box b (0 for a box without area)."""
    w = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    h = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    return w * h / max(1, (a[2] - a[0]) * (a[3] - a[1]))


def drop_ignored(preds, ignore, frac=0.5):
    """Predictions [{'bbox', ...}] not mostly (more than `frac` of their area) inside an ignore region:
    regions a label set declines to judge, so a prediction there is neither a hit nor a miss."""
    return [p for p in preds if not any(inside(p["bbox"], r) > frac for r in ignore)]


def match_boxes(gt_boxes, pred_boxes, iou_threshold=0.5):
    """Greedy one-to-one matching by descending IoU.

    Returns a dict {gt_index: pred_index} for pairs with IoU >= iou_threshold.
    """
    pairs = []
    for gi, g in enumerate(gt_boxes):
        for pi, p in enumerate(pred_boxes):
            v = iou(g, p)
            if v >= iou_threshold:
                pairs.append((v, gi, pi))
    pairs.sort(reverse=True)
    matched, used_g, used_p = {}, set(), set()
    for _, gi, pi in pairs:
        if gi in used_g or pi in used_p:
            continue
        matched[gi] = pi
        used_g.add(gi)
        used_p.add(pi)
    return matched


def percentile(values, q):
    """Linear-interpolated percentile, q in [0, 100]."""
    if not values:
        return None
    s = sorted(values)
    k = (len(s) - 1) * q / 100.0
    lo = int(k)
    hi = min(lo + 1, len(s) - 1)
    return s[lo] + (s[hi] - s[lo]) * (k - lo)
