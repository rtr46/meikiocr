# ./tests/test_compare_models.py
"""Tests for the model comparison tables (bench/compare_models.py)."""

import json

from compare_models import accuracy_table, bold_best, load_reports, parse_name, speed_table, timed_ms


def test_parse_name():
    assert parse_name("meikiocr_cpu_upstream_real-game_p1") == ("meikiocr", "cpu", "upstream", "real-game", 1)
    assert parse_name("hotaru_gpu_new_synth-v2_p2") == ("hotaru", "gpu", "new", "synth-v2", 2)
    assert parse_name("real-game-icons-best") is None


def test_bold_best():
    assert bold_best([0.2, 0.1, None], higher=False) == ["0.200", "**0.100**", ""]
    assert bold_best([0.8, 0.9], higher=True) == ["0.800", "**0.900**"]
    assert bold_best([0.1004, 0.1001], higher=False) == ["**0.100**", "**0.100**"]  # ties at 3 decimals
    assert bold_best([0.5, None], higher=False) == ["0.500", ""]  # nothing to beat


def _report(tmp_path, stem, ms=(), **summary):
    per_image = [{"latency_ms": m} for m in ms]
    (tmp_path / f"{stem}.json").write_text(json.dumps({"summary": summary, "per_image": per_image}), encoding="utf-8")


def test_timed_ms():
    passes = {1: ({}, [900]), 2: ({}, [100, 300]), 3: ({}, [200])}
    assert timed_ms(passes) == [100, 300, 200]  # every pass after the first
    assert timed_ms({1: ({}, [900])}) == [900]  # unless there's only one


def test_tables(tmp_path):
    _report(tmp_path, "meikiocr_cpu_a_real-game_p1", ms=[900, 900], page_cer=0.2)
    _report(tmp_path, "meikiocr_cpu_a_real-game_p2", ms=[100, 300], page_cer=0.2)
    _report(tmp_path, "meikiocr_cpu_a_real-game_p3", ms=[200], page_cer=0.2)
    _report(tmp_path, "meikiocr_cpu_b_real-game_p1", ms=[150], page_cer=0.1)
    _report(tmp_path, "notes", page_cer=0.0)
    reports = load_reports(tmp_path)
    assert set(reports) == {("meikiocr", "cpu", "a", "real-game"), ("meikiocr", "cpu", "b", "real-game")}

    t = accuracy_table(reports, "meikiocr", "cpu", ["a", "b"], [("Games", "real-game", "page_cer", False)])
    assert t.splitlines()[2:] == ["| a | 0.200 |", "| b | **0.100** |"]
    assert accuracy_table(reports, "hotaru", "cpu", ["a", "b"], [("Games", "real-game", "page_cer", False)]) is None

    s = speed_table(reports, ["a", "b"]).splitlines()
    assert s[0] == "|  | meikiocr CPU: game |"
    assert s[2:] == ["| a | 200 |", "| b | **150** |"]  # a: median of passes 2 and 3
