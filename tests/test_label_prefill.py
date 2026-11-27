# ./tests/test_label_prefill.py
"""Model-free tests for tools/label/prefill.py."""

from evaluate import unreviewed
import json

from prefill import dumps, to_ground_truth


def test_to_ground_truth_schema():
    results = [
        {"text": "はい", "is_vertical": False,
         "chars": [{"char": "は", "bbox": [10, 10, 20, 22], "conf": 0.9},
                   {"char": "い", "bbox": [20, 9, 31, 22], "conf": 0.8}]},
        {"text": "", "is_vertical": False, "chars": []},
    ]
    dets = [{"bbox": [11, 10, 30, 21], "conf": 0.9}, {"bbox": [0, 50, 5, 60], "conf": 0.6}]
    gt = to_ground_truth("a.png", 100, 80, results, dets)
    assert gt["image"] == "a.png" and (gt["width"], gt["height"]) == (100, 80)
    assert gt["meta"]["reviewed"] is False
    assert len(gt["lines"]) == 1  # empty line dropped
    line = gt["lines"][0]
    assert line["text"] == "はい" and line["is_vertical"] is False
    assert line["bbox"] == [10, 9, 31, 22]  # detection box widened to cover the chars
    assert line["chars"] == [{"char": "は", "bbox": [10, 10, 20, 22]}, {"char": "い", "bbox": [20, 9, 31, 22]}]


def test_unreviewed():
    items = [("a.png", {"meta": {"reviewed": False}}), ("b.png", {"meta": {"reviewed": True}}),
             ("c.png", {"lines": []})]  # synthetic data has no "reviewed" key: counts as fine
    assert unreviewed(items) == ["a.png"]


def test_dumps_is_compact_and_round_trips():
    gt = to_ground_truth("a.png", 100, 80,
                         [{"text": "\"は", "is_vertical": True,
                           "chars": [{"char": "\"", "bbox": [1, 2, 3, 4], "conf": 1.0},
                                     {"char": "は", "bbox": [1, 5, 3, 9], "conf": 1.0}]}],
                         [{"bbox": [0, 0, 4, 10], "conf": 0.9}])
    text = dumps(gt)
    assert json.loads(text) == gt
    assert '{"char": "は", "bbox": [1, 5, 3, 9]}' in text
    assert '"bbox": [0, 0, 4, 10]' in text


def test_merge_lines_adds_only_lines_the_first_pipeline_missed():
    from prefill import merge_lines
    main = [{"text": "あいう", "bbox": [0, 0, 100, 20]}]
    extra = [{"text": "あいう", "bbox": [2, 1, 98, 21]},        # the same line: dropped
             {"text": "ロゴ", "bbox": [0, 100, 200, 160]}]       # only the default models found it: added
    merged = merge_lines(main, extra)
    assert [(l["text"], l["src"]) for l in merged] == [("あいう", "main"), ("ロゴ", "default")]
