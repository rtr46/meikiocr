# ./tests/test_pseudo_label.py
"""Teacher pseudo-labels (training/pseudo_label.py) and how the detector sampler uses them."""

import random
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "training"))

from pseudo_label import select_lines  # noqa: E402


def _line(text, confs, x=0, vertical=False):
    chars = [{"char": c, "bbox": [x + 10 * i, 0, x + 10 * i + 9, 12], "conf": p} for i, (c, p) in enumerate(zip(text, confs))]
    return {"text": text, "chars": chars, "is_vertical": vertical}


def test_confident_lines_kept_others_ignored():
    results = [_line("あいう", [0.9, 0.8, 0.95]), _line("かき", [0.9, 0.2], x=100), {"text": "", "chars": [], "is_vertical": False}]
    det = [{"bbox": [0, 0, 30, 12]}, {"bbox": [100, 0, 120, 12]}, {"bbox": [200, 0, 220, 12]}]
    lines, ignore = select_lines(results, det, min_line_conf=0.7, min_char_conf=0.4)
    assert [l["text"] for l in lines] == ["あいう"]
    assert lines[0]["bbox"] == [0, 0, 29, 12]          # union of the character boxes
    assert ignore == [[100, 0, 120, 12], [200, 0, 220, 12]]


def test_agreement_with_a_second_teacher():
    results = [_line("あいう", [0.9] * 3), _line("かき", [0.9] * 2, x=100)]
    det = [{"bbox": [0, 0, 30, 12]}, {"bbox": [100, 0, 120, 12]}]
    agree = [("あいう", [0, 0, 30, 12]), ("かぎ", [100, 0, 120, 12])]  # the second teacher reads the other line differently
    lines, ignore = select_lines(results, det, 0.7, 0.4, agree=agree)
    assert [l["text"] for l in lines] == ["あいう"] and len(ignore) == 1


def test_detector_sampler_masks_ignore_regions(tmp_path):
    import cv2
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "training" / "det"))
    from data import ScreenSampler
    img = np.full((400, 600, 3), 255, np.uint8)
    cv2.imwrite(str(tmp_path / "shot.png"), img)
    rec = {"image_path": str(tmp_path / "shot.png"), "width": 600, "height": 400,
           "lines": [{"bbox": [50, 50, 300, 70], "text": "x", "is_vertical": False, "chars": []}],
           "ignore": [[50, 200, 300, 220]]}
    s = ScreenSampler(crop=640, stride=2, max_sides=(600,), jitter=1.0, pseudo=[rec], pseudo_ratio=1.0, crops_per_screen=1)
    _, kernel, mask = s.sample(random.Random(0))
    assert kernel[25:35, 25:150].any()                 # the kept line is a kernel
    assert not mask[100:110, 25:150].any()             # the ignored line is masked out
    assert mask[150:].all() and not kernel[150:].any()
