# ./meikiocr/ocr.py

import copy
import os
import cv2
import numpy as np
from huggingface_hub import hf_hub_download
import onnxruntime as ort
import logging
import unicodedata

logger = logging.getLogger(__name__)
logger.addHandler(logging.NullHandler())

# --- configuration ---
DET_MODEL_REPO = "rtr46/meiki.text.detect.v0"
DET_MODEL_NAME = "meiki.text.detect.v0.1.960x544.onnx"
REC_MODEL_REPO = "rtr46/meiki.txt.recognition.v0"
REC_MODEL_NAME = "meiki.text.rec.v0.960x32.onnx"
VREC_MODEL_NAME = "meiki.text.rec.v0.vertical.32x480.onnx"

INPUT_DET_WIDTH = 960
INPUT_DET_HEIGHT = 544

# Horizontal Recognition Dims
INPUT_REC_HEIGHT = 32
INPUT_REC_WIDTH = 960

# Horizontal lines longer than this many line-heights are read in pieces that
# overlap by HREC_OVERLAP line-heights (the recognizer reports at most 48 chars).
# 0 disables splitting.
HREC_MAX_CHARS = 40
HREC_OVERLAP = 0.5

# Vertical Recognition Dims
INPUT_VREC_WIDTH = 32
INPUT_VREC_HEIGHT = 480
# Columns taller than this (scaled to 32 wide) are read in segments of this height. The vertical
# recognizer reads short inputs much better than ones filling its 480 px (tuned on the benchmark).
VREC_MAX_CONTENT_HEIGHT = 320
VREC_OVERLAP_PX = 64  # Overlap strictly by 64px in the scaled space

# A detected line box mostly inside a larger one of about the same thickness is
# the same line found twice. A much thicker box spans several lines, so a line
# inside it is kept.
DET_CONTAINMENT_THRESHOLD = 0.8
DET_THICKNESS_RATIO = 1.5
DET_CONF_THRESHOLD = 0.5  # default detection threshold: the D-FINE detector's box score...

# Segmentation text detector (DBNet-style): the model predicts a "text kernel" map,
# each line box shrunk by SEG_SHRINK of its thickness on every side (training uses
# the same rule, see training/det/data.py). Boxes are kernels grown back.
SEG_SHRINK = 0.2
SEG_BIN_THRESHOLD = 0.3   # kernel pixels: probability above this
SEG_MIN_AREA = 2          # kernels smaller than this many map cells are noise
SEG_CONF_THRESHOLD = 0.7  # ...and a segmentation box's mean probability (validation sets: as good as 0.5-0.6 in F1,
                          # 20-40% fewer false boxes on game art and UI, see docs/benchmark.md)
SEG_SPLIT_FRAC = 0.65     # a region is split at an interior row (column) whose summed probability is below this share
                          # of the fullest row on both sides of it: rows of dense dialogue touch in the map and join
SEG_MERGE_OVERLAP = 0.6   # pieces of one line are joined back (_merge_row_fragments) when they share this much height
SEG_MERGE_GAP = 0.5       # ...and lie at most this many line heights apart
DET_SEG_MAX_SIDE = 1600   # a segmentation detector reads the screen scaled to at most this long side
DET_SEG_MIN_SIDE = 960    # ...and a smaller screen enlarged to this long side (tiny windows' 8 px text; real-screenshot
                          # desktop line CER 0.356 -> 0.288 against not enlarging, see docs/benchmark.md)
# The vertical recognizer reads best from a column a bit narrower than a segmentation box and offset to
# its left (the geometry D-FINE's boxes have): x1 and x2 move by these fractions of the box width before
# cropping. Tuned on synth-v2 (vertical CER 0.42 -> 0.27); the detection boxes themselves are not changed.
# A vertical model can state its own preference in its ONNX metadata (VREC_CROP_METADATA = "x1,x2"); the
# students from training/rec/ are trained on segmentation-detector boxes and say "0,0".
VREC_SEG_CROP = (-0.07, -0.17)
VREC_CROP_METADATA = "meikiocr.vrec_seg_crop"

X_OVERLAP_THRESHOLD = 0.3
Y_OVERLAP_THRESHOLD = 0.3
EPSILON = 1e-6

# Furigana (_furigana_lines): a kana-only line at most FURIGANA_MAX_RATIO as thick as a line with kanji, ending at most
# FURIGANA_GAP of that line's thickness before it (above a horizontal line, right of a vertical one) and overlapping it
# by at most FURIGANA_OVERLAP
FURIGANA_MAX_RATIO = 0.65
FURIGANA_GAP = 0.6
FURIGANA_OVERLAP = 0.3

SWAPPED_PAIRS = {
    "儡傀": "傀儡",
    "談冗": "冗談",
    "汰淘": "淘汰",
    "沱滂": "滂沱",
    "攣痙": "痙攣",
    "酊酩": "酩酊",
    "麭麺": "麺麭",
    "哭慟": "慟哭",
}

def _crop_interpolation(src_h, dst_h):
    """Bicubic when a recognizer crop is enlarged (small text: sharper strokes, lower CER), else bilinear."""
    return cv2.INTER_CUBIC if dst_h > src_h else cv2.INTER_LINEAR


def _vrec_seg_crop(metadata):
    """The vertical crop adjustment for a vertical model with this ONNX custom metadata (see VREC_SEG_CROP)."""
    value = (metadata or {}).get(VREC_CROP_METADATA)
    if value is None:
        return VREC_SEG_CROP
    try:
        x1, x2 = (float(v) for v in value.split(","))
    except ValueError:
        logger.warning(f"ignoring malformed {VREC_CROP_METADATA} metadata: {value!r}")
        return VREC_SEG_CROP
    return (x1, x2)


def _vrec_crop_box(bbox, adjust=VREC_SEG_CROP):
    """The crop the vertical recognizer reads for a segmentation detector's box (see VREC_SEG_CROP)."""
    x1, y1, x2, y2 = bbox
    w = x2 - x1
    nx1, nx2 = max(0, int(round(x1 + adjust[0] * w))), int(round(x2 + adjust[1] * w))
    if nx2 <= nx1:
        return list(bbox)
    return [nx1, y1, nx2, y2]


def _plan_vertical_segments(y1, y2, scale):
    """Plans how a vertical box spanning [y1, y2) is cut into recognizer inputs.

    `scale` maps original pixels to model pixels (INPUT_VREC_WIDTH / box width).

    Returns (y_starts, segment_h_orig, max_h_scaled): float segment start rows in
    original coordinates, the segment height in original pixels, and the
    maximum content height of a segment in model pixels.
    """
    h_scaled_full = (y2 - y1) * scale

    # Split columns taller than VREC_MAX_CONTENT_HEIGHT into segments of that height
    if h_scaled_full > VREC_MAX_CONTENT_HEIGHT:
        segment_h_orig = VREC_MAX_CONTENT_HEIGHT / scale
        stride_orig = (VREC_MAX_CONTENT_HEIGHT - VREC_OVERLAP_PX) / scale

        y_starts = []
        curr_y = y1
        while curr_y + segment_h_orig < y2:
            y_starts.append(curr_y)
            curr_y += stride_orig

        last_y = y2 - segment_h_orig
        if not y_starts or last_y > y_starts[-1] + 1.0:
            y_starts.append(last_y)
        return y_starts, segment_h_orig, VREC_MAX_CONTENT_HEIGHT

    # Short enough: one input, padded below to 480
    return [y1], y2 - y1, INPUT_VREC_HEIGHT


def _plan_horizontal_segments(x1, x2, line_h, max_chars=None, overlap=None):
    """Cuts a horizontal line spanning [x1, x2) into pieces of at most `max_chars` line-heights.

    Pieces are equal in width and overlap their neighbours by `overlap` line-heights
    on each inner edge. Returns a list of (start, end) int pairs; the line itself
    when it is short enough or splitting is off (max_chars of 0).
    """
    max_chars = HREC_MAX_CHARS if max_chars is None else max_chars
    overlap = HREC_OVERLAP if overlap is None else overlap
    w = x2 - x1
    if max_chars <= 0 or line_h <= 0 or w <= max_chars * line_h:
        return [(x1, x2)]
    count = int(np.ceil(w / (line_h * max_chars)))
    step, pad = w / count, line_h * overlap
    pieces = []
    for k in range(count):
        sx1 = max(x1, int(np.floor(x1 + k * step - (pad if k else 0))))
        sx2 = min(x2, int(np.ceil(x1 + (k + 1) * step + (pad if k < count - 1 else 0))))
        if sx2 - sx1 >= 2:
            pieces.append((sx1, sx2))
    return pieces


def _map_char_box(box, meta, is_vertical):
    """Maps one recognizer character box (model-tensor pixels) to global image coordinates.

    `meta` is the crop_metadata entry of the tensor the box came from.
    Returns [x1, y1, x2, y2] as ints, or None when the box starts in the
    padding (or, for vertical, collapses to zero height).
    """
    gx1, gy1, gx2, gy2 = meta['orig_bbox']
    crop_w, crop_h = gx2 - gx1, gy2 - gy1
    rx1, ry1, rx2, ry2 = box

    if not is_vertical:
        effective_w, effective_h = meta['effective_w'], meta['effective_h']
        if rx1 >= effective_w:
            return None

        # Over-wide lines are scaled below INPUT_REC_HEIGHT, so y maps through
        # the real content height, not the tensor height.
        rx1, rx2 = min(rx1, effective_w), min(rx2, effective_w)
        ry1, ry2 = min(ry1, effective_h), min(ry2, effective_h)
        cx1, cx2 = (rx1 / effective_w) * crop_w, (rx2 / effective_w) * crop_w
        cy1, cy2 = (ry1 / effective_h) * crop_h, (ry2 / effective_h) * crop_h
    else:
        effective_h = meta['effective_h']
        if ry1 >= effective_h:
            return None

        ry1, ry2 = min(ry1, effective_h), min(ry2, effective_h)
        cx1, cx2 = (rx1 / INPUT_VREC_WIDTH) * crop_w, (rx2 / INPUT_VREC_WIDTH) * crop_w
        cy1, cy2 = (ry1 / effective_h) * crop_h, (ry2 / effective_h) * crop_h

    gx1_char, gy1_char = gx1 + int(cx1), gy1 + int(cy1)
    gx2_char, gy2_char = gx1 + int(cx2), gy1 + int(cy2)

    if is_vertical and gy2_char <= gy1_char:
        return None
    return [gx1_char, gy1_char, gx2_char, gy2_char]


def _unshrink(x1, y1, x2, y2, shrink=SEG_SHRINK):
    """Grows a kernel box back to the line box it was shrunk from (see SEG_SHRINK).

    A line of thickness t (shorter side) is shrunk by shrink*t per side, leaving
    t*(1-2*shrink); so each side grows by kernel thickness * shrink/(1-2*shrink).
    """
    d = min(x2 - x1, y2 - y1) * shrink / (1 - 2 * shrink)
    return x1 - d, y1 - d, x2 + d, y2 + d


def _split_bands(region, weights=None, frac=SEG_SPLIT_FRAC):
    """Splits a component (boolean HxW mask of its bounding box) into the bands of a multi-row block.

    A region at least as wide as tall is cut across its rows, a taller one across its columns. Each row's
    (column's) weight is its cells' summed `weights` (the probability map; cell counts if None). A row is a
    gap when its weight is below `frac` of the heaviest row on each side of it: a valley between two lines
    that touch or are joined by thin bridges. Bands thinner than a third of the thickest are edge noise and
    dropped. Returns [(r0, r1, c0, c1)] boxes in the region's cells, one per band (the whole region when
    there is nothing to split)."""
    h, w = region.shape
    across = w >= h
    cells = region if weights is None else np.where(region, weights, 0.0)
    profile = cells.sum(axis=1 if across else 0)
    left = np.maximum.accumulate(profile)
    right = np.maximum.accumulate(profile[::-1])[::-1]
    full = profile > 0
    full[1:-1] = profile[1:-1] >= frac * np.minimum(left[:-2], right[2:])
    runs, start = [], None
    for i, f in enumerate(full):
        if f and start is None:
            start = i
        elif not f and start is not None:
            runs.append((start, i))
            start = None
    if start is not None:
        runs.append((start, len(full)))
    if not frac or len(runs) < 2:
        return [(0, h, 0, w)]
    thickest = max(b - a for a, b in runs)
    out = []
    for a, b in runs:
        if 3 * (b - a) < thickest:
            continue
        band = region[a:b] if across else region[:, a:b]
        other = np.flatnonzero(band.any(axis=0 if across else 1))
        if other.size:
            out.append((a, b, other[0], other[-1] + 1) if across else (other[0], other[-1] + 1, a, b))
    return out


def _boxes_from_text_map(prob, scale_x, scale_y, image_w, image_h, conf_threshold=0.5,
                         bin_threshold=SEG_BIN_THRESHOLD, min_area=SEG_MIN_AREA, split_frac=SEG_SPLIT_FRAC):
    """Line boxes from a segmentation detector's kernel map.

    `prob` is the HxW map; `scale_x`/`scale_y` map one map cell to image pixels.
    Pixels above `bin_threshold` are grouped into 4-connected components. A component
    that is really several touching rows (or columns) is split into its bands
    (_split_bands, `split_frac`; 0 turns it off). Each piece's box is grown back by
    _unshrink, mapped to the image and clamped. Its confidence is the mean probability
    of its cells, and pieces below `conf_threshold` or `min_area` cells are dropped.
    Returns [{'bbox', 'conf'}].
    """
    mask = (prob > bin_threshold).astype(np.uint8)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=4)
    if n <= 1:
        return []
    sums = np.bincount(labels.ravel(), weights=prob.ravel().astype(np.float64), minlength=n)
    boxes = []
    for k in range(1, n):
        x, y, w, h, area = stats[k]
        if area < min_area or sums[k] / area < conf_threshold:
            continue
        region = labels[y:y + h, x:x + w] == k
        pieces = (_split_bands(region, prob[y:y + h, x:x + w], split_frac) if split_frac and min(w, h) > 2
                  else [(0, h, 0, w)])
        for r0, r1, c0, c1 in pieces:
            cells = region[r0:r1, c0:c1]
            n_cells = int(cells.sum())
            if n_cells < min_area:
                continue
            conf = float(prob[y + r0:y + r1, x + c0:x + c1][cells].mean())
            if conf < conf_threshold:
                continue
            # cell k covers [k, k+1) in map units
            x1, y1, x2, y2 = _unshrink(x + c0, y + r0, x + c1, y + r1)
            bx1 = int(np.clip(np.floor(x1 * scale_x), 0, image_w))
            by1 = int(np.clip(np.floor(y1 * scale_y), 0, image_h))
            bx2 = int(np.clip(np.ceil(x2 * scale_x), 0, image_w))
            by2 = int(np.clip(np.ceil(y2 * scale_y), 0, image_h))
            if bx2 > bx1 and by2 > by1:
                boxes.append({'bbox': [bx1, by1, bx2, by2], 'conf': conf})
    return boxes


def _seg_input_size(width, height, max_side, multiple=32, min_side=DET_SEG_MIN_SIDE):
    """Model input size for the segmentation detector: the image scaled so its long side is at most
    `max_side`, or enlarged to `min_side` when shorter, rounded to multiples of `multiple`."""
    long = max(width, height)
    s = min_side / long if long < min_side else min(1.0, max_side / long)
    return (max(multiple, int(round(width * s / multiple)) * multiple),
            max(multiple, int(round(height * s / multiple)) * multiple))


def _merge_row_fragments(text_boxes, overlap=SEG_MERGE_OVERLAP, gap=SEG_MERGE_GAP):
    """Joins pieces of one line that a segmentation map broke apart (faint or dithered glyphs leave holes).

    Two horizontal boxes (h <= w) on the same row are merged when they share at least `overlap` of the
    shorter one's height and the horizontal gap between them is at most `gap` times the taller one's
    height; two vertical boxes likewise along the column. The merged box's confidence is the
    area-weighted mean. Repeats until nothing merges. Returns a new list."""
    boxes = [dict(b) for b in text_boxes]
    merged = True
    while merged:
        merged = False
        for i in range(len(boxes)):
            for j in range(i + 1, len(boxes)):
                a, b = boxes[i]['bbox'], boxes[j]['bbox']
                va, vb = a[3] - a[1] > a[2] - a[0], b[3] - b[1] > b[2] - b[0]
                if va != vb:
                    continue
                # the reading axis (x for rows, y for columns) and the cross axis
                r0, r1, c0, c1 = (1, 3, 0, 2) if va else (0, 2, 1, 3)
                thick_a, thick_b = a[c1] - a[c0], b[c1] - b[c0]
                shared = min(a[c1], b[c1]) - max(a[c0], b[c0])
                space = max(a[r0], b[r0]) - min(a[r1], b[r1])
                if shared < overlap * min(thick_a, thick_b) or space > gap * max(thick_a, thick_b):
                    continue
                area_a = (a[2] - a[0]) * (a[3] - a[1])
                area_b = (b[2] - b[0]) * (b[3] - b[1])
                conf = (boxes[i]['conf'] * area_a + boxes[j]['conf'] * area_b) / max(1, area_a + area_b)
                boxes[i] = {'bbox': [min(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3])],
                            'conf': conf}
                del boxes[j]
                merged = True
                break
            if merged:
                break
    return boxes


def _suppress_contained_boxes(text_boxes, threshold=DET_CONTAINMENT_THRESHOLD,
                              thickness_ratio=DET_THICKNESS_RATIO):
    """Drops detection boxes that duplicate a larger one.

    The detector sometimes returns the same line twice, either as a near-copy
    or as a fragment inside the full box. Boxes are visited largest first (ties
    by confidence); one is dropped when more than `threshold` of its area lies
    inside an already kept box whose thickness (shorter side) is less than
    `thickness_ratio` times its own. Returns the kept boxes in their input order.
    """
    def area(b):
        return max(0, b[2] - b[0]) * max(0, b[3] - b[1])

    def thickness(b):
        return max(1, min(b[2] - b[0], b[3] - b[1]))

    order = sorted(range(len(text_boxes)),
                   key=lambda i: (area(text_boxes[i]['bbox']), text_boxes[i].get('conf', 0.0)), reverse=True)
    kept = []
    for i in order:
        b = text_boxes[i]['bbox']
        a = area(b)
        duplicate = False
        for k in kept:
            kb = text_boxes[k]['bbox']
            iw = min(b[2], kb[2]) - max(b[0], kb[0])
            ih = min(b[3], kb[3]) - max(b[1], kb[1])
            if (iw > 0 and ih > 0 and a > 0 and iw * ih / a > threshold
                    and thickness(kb) < thickness_ratio * thickness(b)):
                duplicate = True
                logger.debug(f"[DET SUPPRESS] {b} lies inside {kb}")
                break
        if not duplicate:
            kept.append(i)
    return [text_boxes[i] for i in sorted(kept)]


def _reading_order(text_boxes):
    """Sorts detection boxes into reading order (ported from Hotaru's orderLines).

    A box taller than wide is a column. Columns that overlap in y and stand at
    most 1.5 column widths apart form a block, read right to left. Rows and
    blocks are placed top to bottom by their top edge, then left to right.
    """
    def is_col(tb):
        x1, y1, x2, y2 = tb['bbox']
        return y2 - y1 > x2 - x1

    cols = [tb for tb in text_boxes if is_col(tb)]
    parent = list(range(len(cols)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i, a in enumerate(cols):
        for j in range(i + 1, len(cols)):
            ax1, ay1, ax2, ay2 = a['bbox']
            bx1, by1, bx2, by2 = cols[j]['bbox']
            width = max(ax2 - ax1, bx2 - bx1)
            x_gap = max(0, ax1 - bx2, bx1 - ax2)
            if min(ay2, by2) > max(ay1, by1) and x_gap < 1.5 * width:
                parent[find(i)] = find(j)

    groups = {}
    for i, c in enumerate(cols):
        groups.setdefault(find(i), []).append(c)
    units = [[tb] for tb in text_boxes if not is_col(tb)]
    units += [sorted(g, key=lambda tb: -tb['bbox'][2]) for g in groups.values()]
    units.sort(key=lambda u: (min(tb['bbox'][1] for tb in u), min(tb['bbox'][0] for tb in u)))
    return [tb for u in units for tb in u]


def group_blocks(results):
    """Groups run_ocr lines into text blocks (e.g. the wrapped rows of one dialogue box).

    Additive to the per-line output: `results` is not changed. Lines with no
    characters are skipped. Two lines of the same orientation and about the same
    thickness (row height or column width, within 1.5x) join when they are
    neighbouring lines of a paragraph (they overlap along the reading direction
    and are less than 1.5 thicknesses apart across it, as in `_reading_order`)
    or pieces of one line (they overlap across it by half a thickness and are
    less than 2 thicknesses apart along it). Rows and columns never share a block.

    Returns a list of {'lines': [indices into results, in output order],
    'is_vertical': bool, 'bbox': [x1, y1, x2, y2], 'text': the lines' text
    joined without a separator}, ordered by each block's first line.
    """
    boxes = {}
    for i, line in enumerate(results):
        if line['chars']:
            bs = [c['bbox'] for c in line['chars']]
            boxes[i] = [min(b[0] for b in bs), min(b[1] for b in bs), max(b[2] for b in bs), max(b[3] for b in bs)]
    idx = sorted(boxes)
    parent = {i: i for i in idx}

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for n, i in enumerate(idx):
        for j in idx[n + 1:]:
            if results[i]['is_vertical'] != results[j]['is_vertical']:
                continue
            a, b = boxes[i], boxes[j]
            v = results[i]['is_vertical']
            # thickness = across the reading direction; gap and overlap measured across / along it
            ta, tb = (a[2] - a[0], b[2] - b[0]) if v else (a[3] - a[1], b[3] - b[1])
            if max(ta, tb) > 1.5 * max(1, min(ta, tb)):
                continue
            t = max(ta, tb)
            # overlap (> 0) or gap (< 0) of the two boxes along and across the reading direction
            along = min(a[3], b[3]) - max(a[1], b[1]) if v else min(a[2], b[2]) - max(a[0], b[0])
            across = min(a[2], b[2]) - max(a[0], b[0]) if v else min(a[3], b[3]) - max(a[1], b[1])
            paragraph = along > 0 and across > -1.5 * t
            same_line = across > 0.5 * min(ta, tb) and along > -2 * t
            if paragraph or same_line:
                parent[find(i)] = find(j)

    groups = {}
    for i in idx:
        groups.setdefault(find(i), []).append(i)
    blocks = []
    for members in sorted(groups.values(), key=lambda g: g[0]):
        bs = [boxes[i] for i in members]
        blocks.append({
            'lines': members,
            'is_vertical': results[members[0]]['is_vertical'],
            'bbox': [min(b[0] for b in bs), min(b[1] for b in bs), max(b[2] for b in bs), max(b[3] for b in bs)],
            'text': ''.join(results[i]['text'] for i in members),
        })
    return blocks


def _nms_1d(candidates, overlap_threshold):
    """1D non-maximum suppression along the reading axis.

    Each candidate is a dict with 'conf' and 'interval' (start, end). Candidates
    are visited by descending confidence; one is dropped if its overlap with an
    already accepted candidate exceeds `overlap_threshold` times the shorter of
    the two intervals. Returns the accepted candidates sorted by interval start.
    The input list is sorted in place.
    """
    candidates.sort(key=lambda c: c['conf'], reverse=True)
    accepted = []
    accepted_intervals = []

    for cand in candidates:
        i1_c, i2_c = cand['interval']
        len_c = i2_c - i1_c + EPSILON
        is_overlap = False

        for i1_a, i2_a in accepted_intervals:
            if (i1_c >= i2_a) or (i1_a >= i2_c):
                continue

            inter_start = max(i1_c, i1_a)
            inter_end = min(i2_c, i2_a)
            inter_len = max(0, inter_end - inter_start)

            len_a = i2_a - i1_a + EPSILON
            min_len = min(len_c, len_a)

            if (inter_len / min_len) > overlap_threshold:
                is_overlap = True
                break

        if not is_overlap:
            logger.debug(
                f"  [NMS ACCEPT] '{cand['char']}' (conf: {cand['conf']:.2f}) at interval {cand['interval']}")
            accepted.append(cand)
            accepted_intervals.append(cand['interval'])
        else:
            logger.debug(
                f"  [NMS SUPPRESS] '{cand['char']}' (conf: {cand['conf']:.2f}) at interval {cand['interval']} due to overlap")

    accepted.sort(key=lambda c: c['interval'][0])
    return accepted


def _fix_swapped_pairs(text, chars):
    """Corrects two-kanji words the recognizer reliably outputs reversed (see SWAPPED_PAIRS).

    Swaps both `text` and the 'char' fields of the matching `chars` entries
    (mutated in place). Every occurrence of each pair is fixed.
    """
    for wrong, correct in SWAPPED_PAIRS.items():
        idx = text.find(wrong)
        while idx != -1 and idx + 1 < len(chars):
            text = text[:idx] + correct + text[idx + 2:]
            chars[idx]['char'], chars[idx + 1]['char'] = chars[idx + 1]['char'], chars[idx]['char']
            idx = text.find(wrong, idx + 2)
    return text, chars


def _is_kana(text):
    """Hiragana, katakana and the long-vowel mark only (NFKC first, so half-width katakana counts)."""
    text = unicodedata.normalize('NFKC', text)
    return bool(text) and all('ぁ' <= c <= 'ゞ' or 'ァ' <= c <= 'ヾ' for c in text)


def _has_kanji(text):
    return any('一' <= c <= '鿿' or '㐀' <= c <= '䶿' or c == '々' for c in text)


def _furigana_lines(lines, max_ratio=FURIGANA_MAX_RATIO, gap=FURIGANA_GAP, overlap=FURIGANA_OVERLAP):
    """Indices of the lines ([{'text', 'bbox', 'is_vertical'}]) that are furigana: kana only, and sitting on a line
    with kanji that is much thicker. On a horizontal line (thickness t = its height) the furigana's centre lies within
    its width and its bottom between gap*t above the line's top and overlap*t below it; on a vertical line (t = its
    width) the same, mirrored, to its right. The furigana is at most max_ratio*t thick."""
    found = set()
    for i, a in enumerate(lines):
        if not _is_kana(a['text']):
            continue
        ax1, ay1, ax2, ay2 = a['bbox']
        for j, b in enumerate(lines):
            if j == i or not _has_kanji(b['text']):
                continue
            bx1, by1, bx2, by2 = b['bbox']
            if b['is_vertical']:
                t = bx2 - bx1
                if (ax2 - ax1 <= max_ratio * t and by1 <= (ay1 + ay2) / 2 <= by2
                        and bx2 - overlap * t <= ax1 <= bx2 + gap * t and ax2 > bx2):
                    found.add(i)
                    break
            else:
                t = by2 - by1
                if (ay2 - ay1 <= max_ratio * t and bx1 <= (ax1 + ax2) / 2 <= bx2
                        and by1 - gap * t <= ay2 <= by1 + overlap * t and ay1 < by1):
                    found.add(i)
                    break
    return found


def _to_bgr(image):
    """Returns `image` as 3-channel BGR: grayscale (HxW or HxWx1) and BGRA are converted.

    3-channel input is returned as is (no copy). BGRA alpha is dropped.
    """
    if image.ndim == 2 or (image.ndim == 3 and image.shape[2] == 1):
        return cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    if image.ndim == 3 and image.shape[2] == 4:
        return cv2.cvtColor(image, cv2.COLOR_BGRA2BGR)
    if image.ndim == 3 and image.shape[2] == 3:
        return image
    raise ValueError(f"Expected a grayscale, BGR or BGRA image, got shape {image.shape}")


def _clamp_region(region, width, height):
    """Clamps an (x1, y1, x2, y2) region to the image; raises ValueError if nothing is left."""
    x1, y1, x2, y2 = (int(round(v)) for v in region)
    x1, x2 = max(0, min(x1, width)), max(0, min(x2, width))
    y1, y2 = max(0, min(y1, height)), max(0, min(y2, height))
    if x2 <= x1 or y2 <= y1:
        raise ValueError(f"region {tuple(region)} has no area inside the {width}x{height} image")
    return x1, y1, x2, y2


def _shift_box(bbox, dx, dy):
    return [bbox[0] + dx, bbox[1] + dy, bbox[2] + dx, bbox[3] + dy]


def _char_at_point(results, x, y):
    """Finds the character under (x, y) in run_ocr results.

    A character box containing the point wins (the smallest, if several do).
    Otherwise, among lines whose box (the union of their character boxes)
    contains the point, the character nearest to it along the reading axis is
    used. Returns (line_index, char_index), or None when no line is under it.
    """
    best, best_area = None, None
    for li, line in enumerate(results):
        for ci, c in enumerate(line['chars']):
            x1, y1, x2, y2 = c['bbox']
            if x1 <= x <= x2 and y1 <= y <= y2:
                area = (x2 - x1) * (y2 - y1)
                if best is None or area < best_area:
                    best, best_area = (li, ci), area
    if best is not None:
        return best

    for li, line in enumerate(results):
        chars = line['chars']
        if not chars:
            continue
        if not (min(c['bbox'][0] for c in chars) <= x <= max(c['bbox'][2] for c in chars)
                and min(c['bbox'][1] for c in chars) <= y <= max(c['bbox'][3] for c in chars)):
            continue
        a = 1 if line['is_vertical'] else 0
        p = y if line['is_vertical'] else x
        dist = [max(c['bbox'][a] - p, p - c['bbox'][a + 2], 0) for c in chars]
        return li, dist.index(min(dist))
    return None


def _choose_providers(requested, available):
    """Picks the execution providers: `requested` if available, else CUDA, else CPU.

    Logs a warning when `requested` is given but unavailable.
    """
    if requested and requested in available:
        return [requested]
    if requested:
        logger.warning(f"Execution provider {requested!r} is not available "
                       f"(available: {', '.join(available)}); choosing automatically")
    if 'CUDAExecutionProvider' in available:
        return ['CUDAExecutionProvider']
    if 'CPUExecutionProvider' in available:
        return ['CPUExecutionProvider']
    return list(available)


def _local_model(path):
    """Checks a user-supplied model path; returns it as a str, or None when not given."""
    if path is None:
        return None
    if not os.path.isfile(path):
        raise FileNotFoundError(f"Model file not found: {path}")
    return str(path)


def _get_model_path(repo_id, filename):
    try:
        return hf_hub_download(repo_id=repo_id, filename=filename, local_files_only=True)
    except Exception:
        logger.warning(f"Error loading model {filename} from local cache")

    try:
        return hf_hub_download(repo_id=repo_id, filename=filename)
    except Exception as e:
        logger.error(f"Error downloading model {filename}: {e}")
        raise


class MeikiOCR:
    def __init__(self, provider=None, max_batch_size=8, warmup=False, det_model=None, rec_model=None,
                 vrec_model=None):
        """
        Initializes the meikiocr pipeline by loading detection and recognition models.

        Args:
            provider (str, optional): The ONNX Runtime execution provider to use. 
                                      Defaults to None, which lets ONNX Runtime choose.
                                      Recommended: 'CUDAExecutionProvider' for NVIDIA GPUs,
                                      'CPUExecutionProvider' for CPU.
            max_batch_size (int, optional): The maximum batch size for the recognition model
                                            to control memory usage. Defaults to 8.
            det_model, rec_model, vrec_model (str, optional): Paths to local ONNX files to use
                                     instead of the Hugging Face models (detector, horizontal and
                                     vertical recognizer), e.g. to test an experimental or quantized
                                     model. Each must keep the original model's inputs and outputs.
            warmup (bool, optional): Run each model once on a blank input during construction,
                                     so the first real call isn't slowed by ONNX Runtime's
                                     lazy initialization. Defaults to False.
        """
        ort.set_default_logger_severity(3)

        det_model_path = _local_model(det_model) or _get_model_path(DET_MODEL_REPO, DET_MODEL_NAME)
        rec_model_path = _local_model(rec_model) or _get_model_path(REC_MODEL_REPO, REC_MODEL_NAME)
        vrec_model_path = _local_model(vrec_model) or _get_model_path(REC_MODEL_REPO, VREC_MODEL_NAME)
        self.model_paths = {'det': det_model_path, 'rec': rec_model_path, 'vrec': vrec_model_path}

        chosen_providers = _choose_providers(provider, ort.get_available_providers())

        sess_opts = ort.SessionOptions()
        sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        sess_opts.add_session_config_entry("session.intra_op.allow_spinning", "0")
        sess_opts.add_session_config_entry("session.inter_op.allow_spinning", "0")

        self.det_session = ort.InferenceSession(det_model_path, sess_options=sess_opts, providers=chosen_providers)
        self.rec_session = ort.InferenceSession(rec_model_path, sess_options=sess_opts, providers=chosen_providers)
        self.vrec_session = ort.InferenceSession(vrec_model_path, sess_options=sess_opts, providers=chosen_providers)

        self.active_provider = self.det_session.get_providers()[0]
        # a single 4-D output (a text-kernel map) means a segmentation detector; else D-FINE boxes
        det_outputs = self.det_session.get_outputs()
        self.det_kind = 'seg' if len(det_outputs) == 1 and len(det_outputs[0].shape) == 4 else 'dfine'
        self.vrec_seg_crop = _vrec_seg_crop(self.vrec_session.get_modelmeta().custom_metadata_map)
        self.max_batch_size = max_batch_size
        logger.info(f"meikiocr initialized on: {self.active_provider}; max_batch_size = {self.max_batch_size}")
        if warmup:
            self.warmup()

    def warmup(self):
        """Runs the detector and both recognizers once on blank inputs (see `warmup` in __init__)."""
        self.run_detection(np.zeros((INPUT_DET_HEIGHT, INPUT_DET_WIDTH, 3), np.uint8))
        self._run_recognition_inference(np.zeros((1, 3, INPUT_REC_HEIGHT, INPUT_REC_WIDTH), np.float32), False)
        self._run_recognition_inference(np.zeros((1, 3, INPUT_VREC_HEIGHT, INPUT_VREC_WIDTH), np.float32), True)

    def run_ocr(self, image, det_threshold=None, rec_threshold=0.1, punct_conf_factor=1.0, region=None):
        """
        Runs the full OCR pipeline on a given image.

        Args:
            image (np.ndarray): The input image in OpenCV format: BGR (HxWx3),
                                BGRA (HxWx4) or grayscale (HxW).
            det_threshold (float): Confidence threshold for text detection (None: the detector's
                                   default, DET_CONF_THRESHOLD or SEG_CONF_THRESHOLD).
            rec_threshold (float): Confidence threshold for character recognition.
            punct_conf_factor (float): Confidence factor for punctuation characters.
                                       Values < 1.0 allow overlapping non-punctuation text to take precedence.
            region (tuple, optional): (x1, y1, x2, y2) in image pixels. Only this part
                                      of the image is read: it is cropped before detection,
                                      so small text in it is detected at a higher effective
                                      resolution. Boxes are still in full-image coordinates.

        Returns:
            list[dict]: A list of dictionaries, where each dictionary contains the
                        recognized 'text' and a list of 'chars' with their bounding
                        boxes and confidence scores for a detected text line.
        """
        image = _to_bgr(image)
        if region is not None:
            x1, y1, x2, y2 = _clamp_region(region, image.shape[1], image.shape[0])
            results = self.run_ocr(image[y1:y2, x1:x2], det_threshold, rec_threshold, punct_conf_factor)
            for line in results:
                for c in line['chars']:
                    c['bbox'] = _shift_box(c['bbox'], x1, y1)
            return results

        text_boxes = self.run_detection(image, det_threshold)
        logger.debug(f"Detection found {len(text_boxes)} text boxes.")
        return self._recognize_boxes(image, text_boxes, rec_threshold, punct_conf_factor)

    def _recognize_boxes(self, image, text_boxes, rec_threshold, punct_conf_factor, indices=None):
        """Recognizes text_boxes[i] for i in `indices` (default: all). Other entries stay empty."""
        results = [{'text': '', 'chars': [], 'is_vertical': False} for _ in range(len(text_boxes))]

        h_indices = []
        v_indices = []
        for i in (range(len(text_boxes)) if indices is None else indices):
            tb = text_boxes[i]
            x1, y1, x2, y2 = tb['bbox']
            w, h = x2 - x1, y2 - y1
            if w <= 0 or h <= 0:
                continue

            if h > w:
                v_indices.append(i)
            else:
                h_indices.append(i)

        if h_indices:
            logger.debug(f"Processing {len(h_indices)} horizontal boxes.")
            self._process_recognition_pipeline(
                image, text_boxes, h_indices, results, rec_threshold, punct_conf_factor, False
            )

        if v_indices:
            logger.debug(f"Processing {len(v_indices)} vertical boxes.")
            v_boxes = text_boxes
            if self.det_kind == 'seg' and any(self.vrec_seg_crop):
                v_boxes = list(text_boxes)
                for i in v_indices:
                    v_boxes[i] = dict(v_boxes[i], bbox=_vrec_crop_box(v_boxes[i]['bbox'], self.vrec_seg_crop))
            self._process_recognition_pipeline(
                image, v_boxes, v_indices, results, rec_threshold, punct_conf_factor, True
            )

        return results

    def frame_cache(self):
        """Returns a FrameCache over this instance, for repeated reads of a mostly static screen."""
        return FrameCache(self)

    def ocr_at_point(self, image, x, y, window=None, **kwargs):
        """
        Reads the text line under a point, e.g. the cursor of a pop-up dictionary.

        Args:
            image (np.ndarray): The input image (BGR, BGRA or grayscale).
            x, y (int): The point, in image pixels.
            window (tuple, optional): (width, height). If given, only a window of this
                                      size centred on the point is read (see `region`
                                      in run_ocr), which is how small text on a large
                                      screen gets detected. Defaults to the whole image.
            **kwargs: det_threshold, rec_threshold, punct_conf_factor, as for run_ocr.

        Returns:
            dict or None: {'line': <run_ocr line dict>, 'index': <index into line['chars']
                          of the character under the point>}, or None if no line is there.
        """
        image = _to_bgr(image)
        region = None
        if window is not None:
            ww, wh = window
            h, w = image.shape[:2]
            x1 = min(max(0, int(x - ww / 2)), max(0, w - ww))
            y1 = min(max(0, int(y - wh / 2)), max(0, h - wh))
            region = (x1, y1, x1 + ww, y1 + wh)
        results = self.run_ocr(image, region=region, **kwargs)
        hit = _char_at_point(results, x, y)
        if hit is None:
            return None
        return {'line': results[hit[0]], 'index': hit[1]}

    def run_detection(self, image, conf_threshold=None, region=None):
        """
        Runs only the text detection part of the pipeline.

        Args:
            image (np.ndarray): The input image in OpenCV format: BGR (HxWx3),
                                BGRA (HxWx4) or grayscale (HxW).
            conf_threshold (float): Confidence threshold for text detection (None: the
                                    detector's default, as for run_ocr).
            region (tuple, optional): (x1, y1, x2, y2): detect only in this part of the
                                      image (see run_ocr). Boxes are in full-image coordinates.

        Returns:
            list[dict]: A list of detected text boxes, in reading order.
                        Each box is a dictionary with 'bbox' and 'conf'.
        """
        image = _to_bgr(image)
        if region is not None:
            x1, y1, x2, y2 = _clamp_region(region, image.shape[1], image.shape[0])
            text_boxes = self.run_detection(image[y1:y2, x1:x2], conf_threshold)
            for tb in text_boxes:
                tb['bbox'] = _shift_box(tb['bbox'], x1, y1)
            return text_boxes

        if self.det_kind == 'seg':
            return self._run_seg_detection(image, SEG_CONF_THRESHOLD if conf_threshold is None else conf_threshold)
        if conf_threshold is None:
            conf_threshold = DET_CONF_THRESHOLD
        det_input, scale = self._preprocess_for_detection(image)
        det_raw = self._run_detection_inference(det_input, scale)
        text_boxes = self._postprocess_detection_results(det_raw, image, conf_threshold)
        return text_boxes

    def run_recognition(self, text_line_images, conf_threshold=0.1, punct_conf_factor=1.0):
        """
        Runs only the text recognition part of the pipeline on a batch of text line images.
        Note: This is an advanced method. `run_ocr` is recommended for general use.
        
        Args:
            text_line_images (list[np.ndarray]): A list of cropped text line images
                                                 (BGR, BGRA or grayscale).
            conf_threshold (float): Confidence threshold for character recognition.
            punct_conf_factor (float): Confidence factor for punctuation characters.
                                       Values < 1.0 allow overlapping non-punctuation text to take precedence.

        Returns:
            list[dict]: A list of recognition results, one for each input image.
        """
        if not text_line_images:
            return []
        text_line_images = [_to_bgr(img) for img in text_line_images]

        text_boxes = [{'bbox': [0, 0, img.shape[1], img.shape[0]]} for img in text_line_images]
        results = [{'text': '', 'chars': [], 'is_vertical': False} for _ in range(len(text_line_images))]

        for i, image in enumerate(text_line_images):
            h, w = image.shape[:2]
            is_vertical = h > w

            rec_batch, valid_indices, crop_metadata = self._preprocess_for_recognition(
                image, [text_boxes[i]], [0], is_vertical
            )
            if rec_batch is None:
                continue

            rec_raw = self._run_recognition_inference(rec_batch, is_vertical)
            temp_results = [{'text': '', 'chars': [], 'is_vertical': False}]
            self._postprocess_recognition_results(
                rec_raw, valid_indices, crop_metadata, conf_threshold, temp_results, punct_conf_factor, is_vertical
            )
            results[i] = temp_results[0]

        return results

    # --- Internal methods ---

    def _preprocess_for_detection(self, image):
        h_orig, w_orig = image.shape[:2]
        scale = min(INPUT_DET_WIDTH / w_orig, INPUT_DET_HEIGHT / h_orig)
        w_resized, h_resized = int(w_orig * scale), int(h_orig * scale)
        resized = cv2.resize(image, (w_resized, h_resized), interpolation=cv2.INTER_LINEAR)
        normalized_resized = resized.astype(np.float32) / 255.0
        tensor = np.zeros((INPUT_DET_HEIGHT, INPUT_DET_WIDTH, 3), dtype=np.float32)
        tensor[:h_resized, :w_resized] = normalized_resized
        tensor = np.transpose(tensor, (2, 0, 1))
        tensor = np.expand_dims(tensor, axis=0)
        return tensor, scale

    def _run_seg_detection(self, image, conf_threshold):
        h, w = image.shape[:2]
        iw, ih = _seg_input_size(w, h, DET_SEG_MAX_SIDE)
        resized = cv2.resize(image, (iw, ih), interpolation=cv2.INTER_AREA if iw < w else cv2.INTER_LINEAR)
        tensor = (resized.astype(np.float32) / 255.0).transpose(2, 0, 1)[None]
        prob = self.det_session.run(None, {self.det_session.get_inputs()[0].name: tensor})[0][0, 0]
        boxes = _boxes_from_text_map(prob, w / prob.shape[1], h / prob.shape[0], w, h, conf_threshold)
        return _reading_order(_suppress_contained_boxes(_merge_row_fragments(boxes)))

    def _run_detection_inference(self, tensor: np.ndarray, scale):
        inputs = {
            self.det_session.get_inputs()[0].name: tensor,
            self.det_session.get_inputs()[1].name: np.array([[INPUT_DET_WIDTH / scale, INPUT_DET_HEIGHT / scale]], dtype=np.int64)
        }
        return self.det_session.run(None, inputs)

    def _postprocess_detection_results(self, raw_outputs: list, image, conf_threshold: float):
        h_orig, w_orig = image.shape[:2]
        _, boxes, scores = raw_outputs
        boxes, scores = boxes[0], scores[0]
        keep = scores > conf_threshold
        confident_boxes, confident_scores = boxes[keep], scores[keep]
        if confident_boxes.shape[0] == 0:
            return []
        max_bounds = np.array([w_orig, h_orig, w_orig, h_orig])
        clamped_boxes = np.clip(confident_boxes, 0, max_bounds).astype(np.int32)
        text_boxes = [{'bbox': box.tolist(), 'conf': float(score)}
                      for box, score in zip(clamped_boxes, confident_scores)]
        text_boxes = _suppress_contained_boxes(text_boxes)
        return _reading_order(text_boxes)

    def _process_recognition_pipeline(self, image, text_boxes, indices, results, rec_threshold, punct_conf_factor, is_vertical):
        rec_batch, valid_indices, crop_metadata = self._preprocess_for_recognition(image, text_boxes, indices, is_vertical)

        if rec_batch is None:
            return

        all_labels_chunks, all_boxes_chunks, all_scores_chunks = [], [], []
        for i in range(0, len(rec_batch), self.max_batch_size):
            batch_chunk = rec_batch[i:i + self.max_batch_size]
            labels_chunk, boxes_chunk, scores_chunk = self._run_recognition_inference(batch_chunk, is_vertical)
            all_labels_chunks.append(labels_chunk)
            all_boxes_chunks.append(boxes_chunk)
            all_scores_chunks.append(scores_chunk)

        all_rec_raw = (
            np.concatenate(all_labels_chunks, axis=0),
            np.concatenate(all_boxes_chunks, axis=0),
            np.concatenate(all_scores_chunks, axis=0)
        )
        self._postprocess_recognition_results(
            all_rec_raw, valid_indices, crop_metadata, rec_threshold, results, punct_conf_factor, is_vertical
        )

    def _preprocess_for_recognition(self, image, text_boxes, indices, is_vertical):
        tensors, valid_indices, crop_metadata = [], [], []

        for i in indices:
            tb = text_boxes[i]
            x1, y1, x2, y2 = tb['bbox']
            crop = image[y1:y2, x1:x2]
            if crop.size == 0:
                continue

            h, w = crop.shape[:2]

            if not is_vertical:
                for sx1, sx2 in _plan_horizontal_segments(x1, x2, h):
                    piece = image[y1:y2, sx1:sx2]
                    new_h = INPUT_REC_HEIGHT
                    new_w = int(round((sx2 - sx1) * new_h / h))

                    if new_w > INPUT_REC_WIDTH:
                        scale_w = INPUT_REC_WIDTH / new_w
                        new_w = INPUT_REC_WIDTH
                        new_h = int(round(new_h * scale_w))

                    resized = cv2.resize(piece, (new_w, new_h), interpolation=_crop_interpolation(piece.shape[0], new_h))
                    pad_w, pad_h = INPUT_REC_WIDTH - new_w, INPUT_REC_HEIGHT - new_h
                    padded = np.pad(resized, ((0, pad_h), (0, pad_w), (0, 0)), constant_values=0)

                    tensor = (padded.astype(np.float32) / 255.0).transpose(2, 0, 1)
                    tensors.append(tensor)
                    valid_indices.append(i)
                    crop_metadata.append({'orig_bbox': [sx1, y1, sx2, y2], 'effective_w': new_w, 'effective_h': new_h})

            else:  # vertical
                scale = INPUT_VREC_WIDTH / w

                logger.debug(
                    f"[Box {i}] Vertical original dims: h={h}, w={w}, scale={scale:.3f}, scaled_h={h * scale:.1f}")

                y_starts, segment_h_orig, max_h_scaled = _plan_vertical_segments(y1, y2, scale)

                for seg_idx, sy1_f in enumerate(y_starts):
                    sy1 = int(round(sy1_f))
                    sy2 = int(round(sy1_f + segment_h_orig))
                    sy2 = min(sy2, y2)

                    segment_crop = image[sy1:sy2, x1:x2]
                    seg_h = segment_crop.shape[0]
                    if seg_h <= 0: continue

                    seg_new_h = min(int(round(seg_h * scale)), max_h_scaled)
                    resized = cv2.resize(segment_crop, (INPUT_VREC_WIDTH, seg_new_h),
                                         interpolation=_crop_interpolation(seg_h, seg_new_h))

                    pad_h = INPUT_VREC_HEIGHT - seg_new_h
                    padded = np.pad(resized, ((0, pad_h), (0, 0), (0, 0)), constant_values=0)

                    tensor = (padded.astype(np.float32) / 255.0).transpose(2, 0, 1)
                    tensors.append(tensor)
                    valid_indices.append(i)

                    logger.debug(
                        f"  -> Segment {seg_idx}: sy1={sy1}, sy2={sy2}, content_h={seg_new_h}, pad_bottom={pad_h}")

                    crop_metadata.append({
                        'orig_bbox': [x1, sy1, x2, sy2],
                        'effective_w': INPUT_VREC_WIDTH,
                        'effective_h': seg_new_h,
                        'segment_idx': seg_idx
                    })

        if not tensors: return None, [], []
        return np.stack(tensors, axis=0), valid_indices, crop_metadata

    def _run_recognition_inference(self, batch_tensor, is_vertical):
        if batch_tensor is None: return []
        if not is_vertical:
            orig_size = np.array([[INPUT_REC_WIDTH, INPUT_REC_HEIGHT]], dtype=np.int64)
            return self.rec_session.run(None, {"images": batch_tensor, "orig_target_sizes": orig_size})
        else:
            orig_size = np.array([[INPUT_VREC_WIDTH, INPUT_VREC_HEIGHT]], dtype=np.int64)
            return self.vrec_session.run(None, {"images": batch_tensor, "orig_target_sizes": orig_size})

    def _postprocess_recognition_results(self, raw_rec_outputs, valid_indices, crop_metadata, rec_conf_threshold,
                                         results, punct_conf_factor, is_vertical):
        labels_batch, boxes_batch, scores_batch = raw_rec_outputs
        candidates_by_idx = {}

        for i, (labels, boxes, scores) in enumerate(zip(labels_batch, boxes_batch, scores_batch)):
            orig_idx = valid_indices[i]
            meta = crop_metadata[i]

            if orig_idx not in candidates_by_idx:
                candidates_by_idx[orig_idx] = []

            logger.debug(f"--- Processing Raw Results for Box {orig_idx} | Seg {meta.get('segment_idx', 0)} ---")

            for lbl, box, scr in zip(labels, boxes, scores):
                if scr < rec_conf_threshold:
                    continue

                char = chr(lbl)
                bbox = _map_char_box(box, meta, is_vertical)
                if bbox is None:
                    continue

                if is_vertical:
                    logger.debug(
                        f"  [KEPT]      '{char}' (conf: {float(scr):.2f}) mapping to global gy={bbox[1]}-{bbox[3]}")
                    interval = (bbox[1], bbox[3])
                else:
                    interval = (bbox[0], bbox[2])

                candidates_by_idx[orig_idx].append({
                    'char': char, 'bbox': bbox, 'conf': float(scr), 'interval': interval
                })

        overlap_threshold = X_OVERLAP_THRESHOLD if not is_vertical else Y_OVERLAP_THRESHOLD

        for orig_idx, candidates in candidates_by_idx.items():
            logger.debug(f"--- Running NMS on Combined Candidates for Box {orig_idx} ---")

            if punct_conf_factor != 1.0:
                for cand in candidates:
                    if unicodedata.category(cand['char']).startswith('P'):
                        cand['conf'] *= punct_conf_factor

            accepted = _nms_1d(candidates, overlap_threshold)

            result_chars = [{'char': c['char'], 'bbox': c['bbox'], 'conf': c['conf']} for c in accepted]
            text = ''.join(c['char'] for c in result_chars)
            text, result_chars = _fix_swapped_pairs(text, result_chars)

            logger.debug(f"--- FINAL TEXT BOX {orig_idx}: {text} ---")
            results[orig_idx] = {'text': text, 'chars': result_chars, 'is_vertical': is_vertical}


class FrameCache:
    """Repeated reads of a mostly static screen (e.g. a game waiting on the same dialogue box).

    `run_ocr` returns the same results as MeikiOCR.run_ocr, but:
    - an identical frame (same pixels, same thresholds) returns the previous
      results without running any model;
    - on a changed frame, detection runs again, and only boxes that are new or
      whose pixels changed are recognized; the rest reuse the previous lines.

    Holds a copy of the last frame. Not thread-safe; use one cache per stream.
    `stats` counts 'frames', 'unchanged_frames', 'reused_lines' and
    'recognized_lines'.
    """

    def __init__(self, ocr):
        self.ocr = ocr
        self.clear()

    def clear(self):
        """Forgets the cached frame."""
        self._frame = self._key = self._boxes = self._results = None
        self.stats = {'frames': 0, 'unchanged_frames': 0, 'reused_lines': 0, 'recognized_lines': 0}

    def run_ocr(self, image, det_threshold=None, rec_threshold=0.1, punct_conf_factor=1.0):
        """Like MeikiOCR.run_ocr (without `region`), reusing what it can from the previous frame."""
        image = _to_bgr(image)
        key = (det_threshold, float(rec_threshold), float(punct_conf_factor))
        self.stats['frames'] += 1
        prev = self._frame if (self._frame is not None and key == self._key
                               and self._frame.shape == image.shape) else None

        if prev is not None and np.array_equal(prev, image):
            self.stats['unchanged_frames'] += 1
            self.stats['reused_lines'] += len(self._results)
            return copy.deepcopy(self._results)

        boxes = self.ocr.run_detection(image, det_threshold)
        previous = {} if prev is None else {tuple(b['bbox']): j for j, b in enumerate(self._boxes)}
        reuse, todo = {}, []
        for i, b in enumerate(boxes):
            j = previous.get(tuple(b['bbox']))
            x1, y1, x2, y2 = b['bbox']
            if j is not None and np.array_equal(prev[y1:y2, x1:x2], image[y1:y2, x1:x2]):
                reuse[i] = j
            else:
                todo.append(i)

        results = self.ocr._recognize_boxes(image, boxes, rec_threshold, punct_conf_factor, indices=todo)
        for i, j in reuse.items():
            results[i] = copy.deepcopy(self._results[j])
        self.stats['reused_lines'] += len(reuse)
        self.stats['recognized_lines'] += len(todo)

        self._frame, self._key = image.copy(), key
        self._boxes, self._results = boxes, copy.deepcopy(results)
        return results

