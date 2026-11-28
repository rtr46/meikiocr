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


def test_boxes_and_text_have_separate_trust():
    results = [_line("あいう", [0.9, 0.8, 0.95]), _line("かき", [0.9, 0.2], x=100), _line("さ", [0.3], x=150),
               {"text": "", "chars": [], "is_vertical": False}]
    det = [{"bbox": [0, 0, 30, 12]}, {"bbox": [100, 0, 120, 12]}, {"bbox": [150, 0, 160, 12]}, {"bbox": [200, 0, 220, 12]}]
    lines, ignore = select_lines(results, det, min_line_conf=0.7, min_char_conf=0.4)
    # "かき" (mean 0.55) is a box label but its text isn't trusted; "さ" (0.3) is neither
    assert [(l["text"], l["text_ok"]) for l in lines] == [("あいう", True), ("かき", False)]
    assert lines[0]["bbox"] == [0, 0, 29, 12]          # union of the character boxes
    assert ignore == [[150, 0, 160, 12], [200, 0, 220, 12]]


def test_agreement_with_a_second_teacher():
    results = [_line("あいう", [0.9] * 3), _line("かき", [0.9] * 2, x=100)]
    det = [{"bbox": [0, 0, 30, 12]}, {"bbox": [100, 0, 120, 12]}]
    agree = [("あいう", [0, 0, 30, 12]), ("かぎ", [100, 0, 120, 12])]  # the second teacher reads the other line differently
    lines, ignore = select_lines(results, det, 0.7, 0.4, agree=agree)
    # both boxes are confirmed; only the line both read the same way has trusted text
    assert [(l["text"], l["text_ok"]) for l in lines] == [("あいう", True), ("かき", False)] and ignore == []
    # a line the second pipeline has no box for is not a label
    lines, ignore = select_lines(results, det, 0.7, 0.4, agree=[("あいう", [0, 0, 30, 12])])
    assert [l["text"] for l in lines] == ["あいう"] and ignore == [[100, 0, 120, 12]]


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


def test_pick_frames_spreads_evenly_per_source(tmp_path):
    from pseudo_label import pick_frames
    paths = [tmp_path / f"gameA-{s:06d}s.jpg" for s in range(0, 100, 4)] + [tmp_path / f"gameB-{s:06d}s.jpg" for s in range(3)]
    picked = pick_frames(paths, 5)
    a = [p for p in picked if p.name.startswith("gameA")]
    b = [p for p in picked if p.name.startswith("gameB")]
    assert len(a) == 5 and len(b) == 3
    secs = [int(p.stem.split("-")[1][:-1]) for p in a]
    assert secs[0] == 0 and secs[-1] >= 72  # spread over the whole video, not its first minutes


def test_confident_unlabeled_text_is_ignored_not_background():
    from pseudo_label import ignore_unconfirmed
    kept = [{"bbox": [0, 0, 100, 20]}]
    found = [("あいう", [0, 0, 100, 20], 0.9),      # the same line as a label: nothing to add
             ("小さい字", [0, 50, 60, 60], 0.8),     # confident, unlabeled: small text the teacher missed
             ("ﾛ|ﾛ", [200, 200, 260, 300], 0.2)]     # unconfident: game art, stays background
    assert ignore_unconfirmed(found, kept, 0.5) == [[0, 50, 60, 60]]


def test_validation_drops_predictions_inside_ignore_regions():
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "training" / "det"))
    pytest = __import__("pytest")
    pytest.importorskip("torch")
    from train import drop_ignored
    pred = [{"bbox": [10, 10, 50, 20]}, {"bbox": [200, 10, 260, 20]}]
    assert drop_ignored(pred, [[0, 0, 60, 30]]) == [pred[1]]



def test_persistent_ui_counts_once():
    from pseudo_label import demote_persistent
    records = [{"lines": [{"bbox": [1830, 840, 1915, 890], "text": "AUTO"},
                          {"bbox": [240, 940, 900 + 10 * i, 975], "text": f"line {i}"}], "ignore": []} for i in range(20)]
    assert demote_persistent(records) == 19                 # the button is kept in the first frame only
    assert [len(r["lines"]) for r in records] == [2] + [1] * 19
    assert all(r["lines"][-1]["text"].startswith("line") for r in records)   # the dialogue stays
    assert records[5]["ignore"] == [[1830, 840, 1915, 890]]



def test_tiles_cover_the_image_at_about_the_teacher_input_size():
    from pseudo_label import plan_tiles
    assert plan_tiles(960, 540) == [(0, 0, 960, 540)]
    tiles = plan_tiles(1920, 1080)
    assert len(tiles) == 4
    assert min(t[0] for t in tiles) == 0 and max(t[2] for t in tiles) == 1920
    assert min(t[1] for t in tiles) == 0 and max(t[3] for t in tiles) == 1080
    assert tiles[0][2] > tiles[1][0]                           # neighbours overlap
    assert len(plan_tiles(3840, 2160)) == 16


def test_merge_tiled_keeps_sharp_tile_lines_and_ignores_cut_ones():
    from pseudo_label import merge_tiled
    w, h = 200, 100
    tiles = [(0, 0, 120, 100), (80, 0, 200, 100)]
    full = [{"bbox": [10, 10, 190, 40], "conf": 0.9}]          # the whole frame merged two lines into one box
    left = [{"bbox": [10, 10, 60, 22], "conf": 0.8}, {"bbox": [10, 28, 60, 40], "conf": 0.8},
            {"bbox": [90, 60, 120, 70], "conf": 0.7}]          # the last touches the left tile's inner edge: cut
    right = [{"bbox": [130, 80, 150, 90], "conf": 0.9}, {"bbox": [10, 11, 60, 22], "conf": 0.6}]  # a repeat
    kept, ignore = merge_tiled(full, [(tiles[0], left), (tiles[1], right)], w, h)
    assert sorted(k["bbox"] for k in kept) == [[10, 10, 60, 22], [10, 28, 60, 40], [130, 80, 150, 90]]
    assert ignore == [[90, 60, 120, 70]]


def test_teacher_authority_splits_furigana_and_judges_unseen_finds():
    from pseudo_label import split_furigana, teacher_reads_text, unseen_by_teacher
    chars = lambda text, x, y, w, h, conf=0.9: [{"char": c, "bbox": [x + i * w, y, x + (i + 1) * w, y + h], "conf": conf}
                                                for i, c in enumerate(text)]
    results = [{"text": "久しいな小僧", "chars": chars("久しいな小僧", 420, 520, 26, 25), "is_vertical": False},
               {"text": "ひさ", "chars": chars("ひさ", 422, 506, 9, 11), "is_vertical": False}]
    det = [{"bbox": [418, 518, 578, 547]}, {"bbox": [421, 505, 441, 518]}]
    kept, kept_det, furigana = split_furigana(results, det)
    assert [r["text"] for r in kept] == ["久しいな小僧"] and kept_det == det[:1]
    assert furigana == [[421, 505, 441, 518]]
    found = [("久しいな小僧", [418, 518, 578, 547], 0.9),   # the teacher's line
             ("ここここ", [40, 40, 200, 60], 0.8),          # hearts in a HUD corner: no teacher box near
             ("ラインは出てる", [700, 690, 1000, 713], 0.8)]  # a subtitle the teacher's detector missed
    assert unseen_by_teacher(found, [b["bbox"] for b in kept_det] + furigana) == [1, 2]
    hearts = {"text": "♡♡", "chars": chars("ここ", 40, 40, 20, 20, conf=0.4)}
    subtitle = {"text": "ラインは出てる", "chars": chars("ラインは出てる", 700, 690, 40, 23, conf=0.87)}
    glyph = {"text": "R3", "chars": chars("R3", 326, 916, 10, 13, conf=0.93)}
    assert not teacher_reads_text(hearts, 0.6)      # unconfident: a negative
    assert teacher_reads_text(subtitle, 0.6)        # confident Japanese: an ignore region, not a negative
    assert not teacher_reads_text(glyph, 0.6)       # confident, but no Japanese: a button glyph, a negative


def test_detector_sampler_weighs_negatives_and_keeps_old_draws(tmp_path):
    import cv2
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "training" / "det"))
    from data import ScreenSampler
    img = np.full((400, 600, 3), 255, np.uint8)
    cv2.imwrite(str(tmp_path / "shot.png"), img)
    rec = {"image_path": str(tmp_path / "shot.png"), "width": 600, "height": 400,
           "lines": [{"bbox": [50, 50, 300, 70], "text": "x", "is_vertical": False, "chars": []}],
           "ignore": [[50, 200, 300, 220]]}
    kw = dict(crop=640, stride=2, max_sides=(600,), jitter=1.0, pseudo_ratio=1.0, crops_per_screen=2)
    old = ScreenSampler(pseudo=[rec], **kw).samples(random.Random(3))
    new = ScreenSampler(pseudo=[dict(rec, negatives=[])], negative_weight=3.0, negative_crops=0.5,
                        **kw).samples(random.Random(3))
    assert all((a[1] == b[1]).all() and (a[2] == b[2]).all() for a, b in zip(old, new))  # no negatives: same draws
    s = ScreenSampler(pseudo=[dict(rec, negatives=[[400, 300, 500, 340]])], negative_weight=3.0, **kw)
    _, _, mask = s.sample(random.Random(0))
    assert (mask[150:170, 200:250] == 3.0).all() and mask[:20].max() == 1.0


def test_a_miss_is_taught_only_when_the_teacher_reads_japanese_confidently():
    def line(text, y, conf):
        return {"text": text, "is_vertical": False,
                "chars": [{"char": c, "bbox": [i * 20, y, i * 20 + 20, y + 20], "conf": conf} for i, c in enumerate(text)]}
    res = [line("あいう", 0, 0.9), line("かきく", 50, 0.9), line("ロロ", 100, 0.55), line("10", 150, 0.95),
           line("R1", 200, 0.93)]
    det = [{"bbox": [0, y, 60, y + 20]} for y in (0, 50, 100, 150, 200)]
    agree = [("あいう", [0, 0, 60, 20])]  # the student found only the first line
    lines, ignore = select_lines(res, det, 0.7, 0.4, agree, box_agree=False, alone_conf=0.7)
    assert [l["text"] for l in lines] == ["あいう", "かきく"]   # a confident Japanese miss is taught
    assert ignore == [[0, 100, 60, 120], [0, 150, 60, 170], [0, 200, 60, 220]]  # an unconfident read, a counter and
    #                                                           a button glyph aren't: neither taught nor punished
    lines, _ = select_lines(res, det, 0.7, 0.4, agree, box_agree=False)
    assert len(lines) == 5                                      # without alone_conf, as before


def test_teacher_text_trusts_a_confident_reading_whatever_the_student_reads():
    def line(text, y, confs):
        return {"text": text, "is_vertical": False,
                "chars": [{"char": c, "bbox": [i * 20, y, i * 20 + 20, y + 20], "conf": confs[i]} for i, c in enumerate(text)]}
    res = [line("あいう", 0, [0.95] * 3),          # the student read it the same: text_ok, agrees
           line("かきく", 50, [0.95] * 3),         # the student misread it: still text_ok (a hard example)
           line("さしす", 100, [0.99, 0.99, 0.5]),  # one doubtful character: not trusted
           line("R1", 150, [0.95, 0.95])]          # confident, but no Japanese: not trusted
    det = [{"bbox": [0, y, 60, y + 20]} for y in (0, 50, 100, 150)]
    agree = [("あいう", [0, 0, 60, 20]), ("かさく", [0, 50, 60, 70]), ("さしす", [0, 100, 60, 120]), ("R1", [0, 150, 40, 170])]
    lines, _ = select_lines(res, det, 0.7, 0.4, agree, teacher_text=(0.9, 0.6))
    assert [(l["text"], l["text_ok"], l["agrees"]) for l in lines] == [
        ("あいう", True, True), ("かきく", True, False), ("さしす", False, True), ("R1", False, True)]
    lines, _ = select_lines(res, det, 0.7, 0.4, agree)                          # the agreement rule, as before
    assert [l["text_ok"] for l in lines] == [True, False, True, True] and "agrees" not in lines[0]


def test_second_teacher_trusts_only_identical_japanese_readings():
    from second_teacher import agree, teacher_box
    assert agree("ラインは出てる？", "ラインは出てる?")     # the same after NFKC
    assert agree("あいう えお", "あいうえお")              # spaces don't count
    assert not agree("ラインは出てる", "ラインは出でる")   # one character differs
    assert not agree("AUTO", "AUTO")                       # identical, but no Japanese to learn
    assert not agree("", "")
    # a 20 px line in a 1920x1080 frame scaled to 960x540, widened 0.1 x its height per side
    assert teacher_box([100, 200, 300, 220], 0.5, 960, 540) == (49, 99, 102, 12)
    assert teacher_box([0, 0, 2, 2], 0.5, 960, 540) is None   # too small to read


def test_distill_maps_teacher_cells_back_to_frame_pixels():
    from types import SimpleNamespace as NS
    from second_teacher import teacher_chars
    ln = NS(chars=[NS(text="あ", x0=0.0, x1=10.0), NS(text="い", x0=10.0, x1=21.0)])
    # the crop started at x 49 of a frame scaled by 0.5; the line spans rows 200-220 of the full frame
    out = teacher_chars(ln, (49, 99, 102, 12), 0.5, [100, 200, 300, 220])
    assert out == [{"char": "あ", "bbox": [98.0, 200, 118.0, 220], "conf": 1.0},
                   {"char": "い", "bbox": [118.0, 200, 140.0, 220], "conf": 1.0}]

