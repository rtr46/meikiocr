# ./tests/test_bench_metrics.py
"""Tests for the benchmark scoring code (bench/metrics.py, bench/evaluate.py)."""

import pytest

from metrics import drop_ignored, edit_distance, inside, iou, match_boxes, percentile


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


def test_inside_and_drop_ignored():
    assert inside([0, 0, 10, 10], [0, 0, 100, 100]) == 1.0
    assert inside([0, 0, 10, 10], [5, 0, 100, 100]) == pytest.approx(0.5)
    assert inside([0, 0, 0, 10], [0, 0, 100, 100]) == 0.0   # no area
    preds = [{"bbox": [10, 10, 50, 20]}, {"bbox": [200, 10, 260, 20]}, {"bbox": [45, 10, 85, 20]}]
    # the first lies wholly in the region, the third only a quarter: only the first is dropped
    assert drop_ignored(preds, [[0, 0, 55, 30]]) == preds[1:]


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



def test_evaluate_image_ignore_regions():
    evaluate = pytest.importorskip("evaluate")
    gt = {"lines": [{"text": "はい", "bbox": [0, 0, 100, 20], "is_vertical": False}],
          "ignore": [[400, 400, 700, 600]]}
    det = [{"bbox": [0, 0, 100, 20]}, {"bbox": [500, 500, 600, 520]}, {"bbox": [650, 500, 800, 520]}]
    results = [{"text": "はい", "is_vertical": False}, {"text": "Gameplay", "is_vertical": False},
               {"text": "xy", "is_vertical": False}]
    s = evaluate.evaluate_image(gt, results, det, 0.5)
    assert s["pred_lines"] == 2  # the line inside the ignore region is gone, the one mostly outside stays
    assert s["fp_chars"] == 2
    assert s["page_errors"] == 2  # "はい" + "xy"


def test_detection_recall_by_size():
    evaluate = pytest.importorskip("evaluate")
    gt = {"lines": [
        {"text": "小さい", "bbox": [0, 0, 36, 12], "is_vertical": False, "size": 12},
        {"text": "小さい", "bbox": [0, 30, 36, 42], "is_vertical": False, "size": 12},
        {"text": "大きい", "bbox": [0, 100, 90, 130], "is_vertical": False, "size": 30},
    ]}
    det = [{"bbox": [0, 0, 36, 12]}, {"bbox": [0, 100, 90, 130]}]
    results = [{"text": "小さい", "is_vertical": False}, {"text": "大きい", "is_vertical": False}]
    s = evaluate.summarize([evaluate.evaluate_image(gt, results, det, 0.5)], [1.0])
    assert s["det_recall_small"] == pytest.approx(0.5)
    assert s["det_recall_large"] == pytest.approx(1.0)
    assert s["det_recall_medium"] is None


def test_hotaru_to_results():
    from engines import hotaru_to_results

    out = {"boxes": [
        {"text": "はい", "chars": [{"c": "は", "x": 10, "y": 5, "w": 8, "h": 12},
                                 {"c": "い", "x": 18, "y": 5, "w": 9, "h": 12}]},
        {"text": "", "chars": []},
        {"text": "縦", "vertical": True, "chars": [{"c": "縦", "x": 50, "y": 0, "w": 10, "h": 10}]},
    ]}
    results, det = hotaru_to_results(out)
    assert [r["text"] for r in results] == ["はい", "縦"]  # empty lines are invisible
    assert [r["is_vertical"] for r in results] == [False, True]  # missing flag = horizontal
    assert det[0]["bbox"] == [10, 5, 27, 17]  # union of the line's char boxes
    assert results[0]["chars"][1] == {"char": "い", "bbox": [18, 5, 27, 17]}


def test_size_buckets():
    evaluate = pytest.importorskip("evaluate")
    assert evaluate.size_bucket(10) == "small"
    assert evaluate.size_bucket(16) == "medium"
    assert evaluate.size_bucket(30) == "large"
    # without a recorded size: the largest char box across the line
    line = {"is_vertical": False, "bbox": [0, 0, 50, 20],
            "chars": [{"bbox": [0, 2, 10, 14]}, {"bbox": [10, 0, 20, 15]}]}
    assert evaluate.line_size(line) == 15
    assert evaluate.line_size(dict(line, size=12)) == 12


def test_gt_read_boxes_widen_like_the_seg_detector():
    from evaluate import gt_read_boxes
    gt = {"width": 100, "height": 100,
          "lines": [{"bbox": [10, 10, 60, 30], "is_vertical": False}, {"bbox": [80, 5, 90, 95], "is_vertical": True}]}
    assert gt_read_boxes(gt) == [[8, 8, 62, 32], [79, 4, 91, 96]]   # 0.1 x the thickness (20 / 10 px) on every side

