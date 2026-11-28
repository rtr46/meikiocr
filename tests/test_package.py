# ./tests/test_package.py
"""training/package.py: a release folder carries no local paths."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "training"))

from package import run_dir, scrub  # noqa: E402


def test_scrub_makes_paths_relative_and_hides_the_home_folder():
    root, home = Path("C:/work/meikiocr"), Path("C:/Users/someone")
    cfg = {"val_data": str(root / "bench" / "data" / "det-val"), "init": "C:/work/meikiocr/training/runs/a/best.pt",
           "extra": [str(home / "fonts" / "x.ttf"), "plain"], "iters": 6000}
    out = scrub(cfg, root, home)
    assert out["val_data"].replace("\\", "/") == "bench/data/det-val"
    assert out["init"] == "training/runs/a/best.pt"
    assert out["extra"][0].replace("\\", "/") == "~/fonts/x.ttf" and out["extra"][1] == "plain"
    assert out["iters"] == 6000


def test_run_dir_finds_the_training_run():
    assert run_dir("training/runs/hrec-r4/rec.onnx").name == "hrec-r4"
    assert run_dir("training/release/tmbb/new/recognize.onnx") is None
