# ./tests/test_bench_metrics.py
"""Tests for the benchmark scoring code (bench/metrics.py, bench/evaluate.py)."""

import pytest

from metrics import edit_distance, iou, match_boxes, percentile


@pytest.mark.parametrize("a,b,d", [
    ("", "", 0), ("abc", "", 3), ("", "ab", 2), ("kitten", "sitting", 3),
    ("冗談", "談冗", 2), ("こんにちは", "こんにちわ", 1),
])
def test_edit_distance(a, b, d):
    assert edit_distance(a, b) == d
    assert edit_distance(b, a) == d


def test_iou():
    assert iou([0, 0, 10, 10], [0, 0, 10, 10]) == 1.0
    assert iou([0, 0, 10, 10], [10, 0, 20, 10]) == 0.0
    assert iou([0, 0, 10, 10], [5, 0, 15, 10]) == pytest.approx(50 / 150)


def test_match_boxes_one_to_one_best_first():
    gt = [[0, 0, 10, 10], [20, 0, 30, 10]]
    pred = [[1, 0, 11, 10], [0, 0, 10, 10], [50, 50, 60, 60]]
    assert match_boxes(gt, pred, 0.5) == {0: 1}  # pred 0 can't also take gt 0; gt 1 unmatched


def test_percentile():
    assert percentile([], 50) is None
    assert percentile([5], 95) == 5
    assert percentile([1, 2, 3, 4], 50) == pytest.approx(2.5)


def test_evaluate_image_normalizes_and_counts_misses():
    evaluate = pytest.importorskip("evaluate")
    gt = {"lines": [
        {"text": "はい？", "bbox": [0, 0, 100, 20], "is_vertical": False},
        {"text": "いいえ", "bbox": [0, 50, 100, 70], "is_vertical": False},
    ]}
    det = [{"bbox": [0, 0, 100, 20]}, {"bbox": [500, 500, 600, 520]}]
    results = [{"text": "はい?", "is_vertical": False}, {"text": "xx", "is_vertical": False}]

    s = evaluate.evaluate_image(gt, results, det, 0.5)
    assert s["matched"] == 1
    assert s["errors"]["h"] == 0 + 3  # "？" == "?" after NFKC; second GT line missed entirely
    assert s["fp_chars"] == 2

    raw = evaluate.evaluate_image(gt, results, det, 0.5, normalize=False)
    assert raw["errors"]["h"] == 1 + 3
