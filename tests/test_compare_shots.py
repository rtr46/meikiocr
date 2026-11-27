# ./tests/test_compare_shots.py
"""Tests for the side-by-side pictures (bench/compare_shots.py)."""

from compare_shots import drop_ignored


def test_drop_ignored_keeps_lines_and_boxes_aligned():
    results = [{"text": "a"}, {"text": "b"}, {"text": "c"}]
    det_boxes = [{"bbox": [0, 0, 10, 10]}, {"bbox": [96, 0, 106, 10]}, {"bbox": [94, 0, 104, 10]}]
    # box 0 lies outside, box 1 is 60% inside (dropped), box 2 is 40% inside (kept)
    kept_results, kept_boxes = drop_ignored(results, det_boxes, [[100, 0, 200, 10]])
    assert [r["text"] for r in kept_results] == ["a", "c"]
    assert [b["bbox"] for b in kept_boxes] == [[0, 0, 10, 10], [94, 0, 104, 10]]
    assert drop_ignored(results, det_boxes, []) == (results, det_boxes)
