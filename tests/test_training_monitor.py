# ./tests/test_training_monitor.py
"""The training display's pure helpers (training/monitor.py) and the detector val breakdown (training/det/diagnostics.py)."""

import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "training"))

from diagnostics import ValStats, analyze, pick_preview_items, render_preview  # noqa: E402
from monitor import RunMonitor, eta_seconds, load_records, parse_legacy_log, sparkline, vals_left  # noqa: E402

LEGACY = """config: {"name": "r", "variant": "small", "iters": 300, "val_every": 100}
iter 50 loss 1.8598 bce 0.9146 dice 0.9452 lr 2.04e-04 1.62 it/s data-wait 41%
iter 100 loss 1.3069 bce 0.5644 dice 0.7426 lr 4.04e-04 4.59 it/s data-wait 0%
val precision 0.8512 recall 0.8183 f1 0.8344 ms_per_image 86.3263 recall_small 0.7613 (iter 100)
iter 150 loss 0.9 bce 0.4 dice 0.5 lr 6.04e-04 4.62 it/s data-wait 0%
resumed at iter 100
config: {"name": "r", "variant": "small", "iters": 300, "val_every": 100}
iter 150 loss 0.8 bce 0.4 dice 0.4 lr 6.04e-04 4.62 it/s data-wait 0%
"""


def test_parse_legacy_log():
    recs = parse_legacy_log(LEGACY)
    train = [r for r in recs if r["type"] == "train"]
    assert [r["iter"] for r in train] == [50, 100, 150]
    assert train[-1]["loss"] == 0.8  # the record the interrupted run wrote past its checkpoint is gone
    assert train[0]["data_wait"] == pytest.approx(0.41)
    (val,) = [r for r in recs if r["type"] == "val"]
    assert val["iter"] == 100 and val["f1"] == pytest.approx(0.8344) and val["recall_small"] == pytest.approx(0.7613)
    assert val["best"] == pytest.approx(0.8344)
    assert [r for r in recs if r["type"] == "start"][-1]["total_iters"] == 300


def test_vals_left_and_eta():
    assert vals_left(0, 20000, 2000) == 10
    assert vals_left(1999, 20000, 2000) == 10
    assert vals_left(2000, 20000, 2000) == 9
    assert vals_left(0, 2500, 1000) == 3  # 1000, 2000 and the final one at 2500
    assert eta_seconds(1000, 2000, 10.0) == pytest.approx(100)
    assert eta_seconds(1000, 2000, 10.0, val_every=500, val_seconds=5) == pytest.approx(110)
    assert eta_seconds(2000, 2000, 10.0) == 0
    assert eta_seconds(10, 2000, None) is None


def test_sparkline():
    assert sparkline([]) == ""
    assert len(set(sparkline([1, 1, 1]))) == 1
    s = sparkline(list(range(100)), width=10)
    assert len(s) == 10 and s[0] == "▁" and s[-1] == "█"
    assert len(sparkline([float("nan"), 1, 2])) == 2


def test_monitor_writes_records_and_resume_drops_later_ones(tmp_path):
    mon = RunMonitor(tmp_path, 300, val_every=100, config={"iters": 300}, live=False)
    for it in (50, 100, 150):
        mon.train(it, quiet=True, loss=1.0, bce=0.5, dice=0.5, lr=1e-3, its=4.0)
    assert mon.val(100, {"f1": 0.5, "precision": 0.5, "recall": 0.5, "worst": []}, seconds=2.0)
    assert not mon.val(100, {"f1": 0.4}, seconds=2.0)
    mon.close("interrupted")

    mon = RunMonitor(tmp_path, 300, start_iter=100, val_every=100, live=False)
    mon.close()
    recs, legacy = load_records(tmp_path)
    assert not legacy
    assert [r["iter"] for r in recs if r["type"] == "train"] == [50, 100]
    assert mon.best["f1"] == 0.5
    json.dumps(recs)  # all serialisable


def test_analyze_and_summarize():
    lines = [{"bbox": [0, 0, 100, 10], "size": 10, "is_vertical": False},
             {"bbox": [0, 20, 100, 50], "size": 30, "is_vertical": False},
             {"bbox": [200, 0, 220, 100], "size": 20, "is_vertical": True}]
    pred = [{"bbox": [0, 0, 100, 10]}, {"bbox": [200, 0, 220, 100]}, {"bbox": [300, 300, 340, 330]}]
    a = analyze(lines, pred, {0: 0, 2: 1})
    assert (a["tp"], a["fn"], a["fp"]) == (2, 1, 1)
    assert a["gt_size"]["large"] == [0, 1] and a["gt_orient"]["vertical"] == [1, 1]
    assert a["pred_size"]["large"] == [0, 1]  # the 30 px thick false positive
    stats = ValStats()
    stats.add("a", a)
    stats.add("b", analyze(lines[:1], pred[:1], {0: 0}))
    out = stats.summarize()
    assert out["recall"] == pytest.approx(3 / 4) and out["precision"] == pytest.approx(3 / 4)
    assert out["recall_small"] == 1.0 and out["recall_large"] == 0.0 and out["recall_vertical"] == 1.0
    assert (out["fn"], out["fp"]) == (1, 1)
    assert out["worst"][0]["image"] == "a"


def test_pick_preview_items_and_render():
    items = [("p0", [{"size": 30, "bbox": [0, 0, 1, 1]}]),
             ("p1", [{"size": 10, "bbox": [0, 0, 1, 1]}] * 3),
             ("p2", [{"size": 20, "is_vertical": True, "bbox": [0, 0, 1, 1]}])]
    assert pick_preview_items(items, 2) == [1, 2]
    assert pick_preview_items(items, 0) == []
    img = np.zeros((60, 80, 3), np.uint8)
    out = render_preview(img, np.random.rand(30, 40).astype(np.float32), [{"bbox": [1, 1, 20, 10]}],
                         [{"bbox": [30, 30, 50, 40]}], {}, label="x", max_width=100)
    assert out.shape[1] == 100 and out.ndim == 3
