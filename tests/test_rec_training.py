# ./tests/test_rec_training.py
"""Recognizer training (training/rec/): targets decode back to the characters, and the exported
model's in-graph decoding follows the upstream recognizers' output contract."""

import importlib.util
from pathlib import Path

import numpy as np
import pytest

REC = Path(__file__).resolve().parent.parent / "training" / "rec"


def _load(name):
    # training/det has modules of the same names, so load these by path
    spec = importlib.util.spec_from_file_location(f"rec_{name}", REC / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


data = _load("data")


def test_dense_targets_mark_centres_classes_and_boxes():
    chars = [(7, 10.0, 40.0, 2.0, 30.0), (9, 44.0, 70.0, 0.0, 32.0)]
    heat, cls, reg, mask = data.dense_targets(chars, [], 480, 4)
    assert heat.shape == (120,) and mask.all()
    assert set(np.flatnonzero(heat == 1.0)) == {int(25 // 4), int(57 // 4)}
    for c, u1, u2, v1, v2 in chars:
        slots = np.flatnonzero(cls == c)
        assert len(slots) >= 1
        for j in slots:  # every core slot's box decodes back to the character
            centre = (j + 0.5) * 4
            got = (centre - reg[j, 0] * 32, centre + reg[j, 1] * 32, reg[j, 2] * 32, reg[j, 3] * 32)
            assert got == pytest.approx((u1, u2, v1, v2), abs=1e-4)
    assert (cls[(cls != 7) & (cls != 9)] == -1).all()


def test_dense_targets_ignore_cut_characters():
    heat, cls, reg, mask = data.dense_targets([(3, 0.0, 30.0, 0.0, 32.0)], [(300.0, 320.0)], 480, 4)
    assert mask[75:80].sum() == 0 and mask[:70].all()


@pytest.mark.parametrize("vertical", [True, False])
def test_line_sampler_targets_lie_in_the_content(vertical):
    gen = pytest.importorskip("generate")
    fonts = gen.find_fonts()
    if not fonts:
        pytest.skip("no Japanese fonts")
    corpus = gen.Corpus([(["こんにちは世界", "テストです。", "ゲーム「開始」"], 1.0)])
    vocab = {ord(c): i for i, c in enumerate(sorted(set("こんにちは世界テストです。ゲーム「開始」")))}
    sampler = data.LineSampler(vertical, vocab, corpus=corpus, fonts=fonts, exclude=set(), seed=1)
    for _ in range(5):
        img, t = sampler.sample()
        assert img.shape == ((3, 480, 32) if vertical else (3, 32, 960)) and img.dtype == np.float32
        assert 0 <= img.min() and img.max() <= 1
        length = 480 if vertical else 960
        for c, u1, u2, v1, v2 in t["chars"]:
            assert 0 <= u1 < u2 <= length and c in vocab.values()
        assert len(t["text"]) == len(t["chars"])


def test_citation_marks_are_drawn_small_and_raised_and_off_by_default():
    gen = pytest.importorskip("generate")
    fonts = gen.find_fonts()
    if not fonts:
        pytest.skip("no Japanese fonts")
    text = "こんにちは世界テストです。ゲーム「開始」"
    corpus = gen.Corpus([([text], 1.0)])
    vocab = {ord(c): i for i, c in enumerate(sorted(set(text + "[]0123456789要出典注釈")))}
    kw = dict(corpus=corpus, fonts=fonts[:1], exclude=set())
    on = data.LineSampler(False, vocab, seed=3, cite_ratio=1.0, **kw)
    font = gen.FontInfo.get(fonts[0]).load(24, on.rng)[0]
    seen = 0
    for _ in range(10):
        line = on._layout_with_citations(font, 24, text, 0, 0)
        marks = [c for c in line if c[4] is not None]
        plain = [c for c in line if c[4] is None]
        if not marks:
            continue
        seen += 1
        assert "".join(c[0] for c in marks).startswith("[") and "]" in "".join(c[0] for c in marks)
        assert "".join(c[0] for c in plain) == text  # the line's own text is all there, in order
        height = lambda c: c[1][3] - c[1][1]
        assert max(height(c) for c in marks) < max(height(c) for c in plain)
        assert all(line[i][1][0] <= line[i + 1][1][0] + 1 for i in range(len(line) - 1))  # left to right
    assert seen == 10
    # off by default: the same blocks as before, draw for draw
    a = data.LineSampler(False, vocab, seed=5, **kw)
    b = data.LineSampler(False, vocab, seed=5, cite_ratio=0.0, **kw)
    for _ in range(3):
        (ia, ta), (ib, tb) = a.sample(), b.sample()
        assert ta["text"] == tb["text"] and np.array_equal(ia, ib)


def test_exported_decoding_contract():
    torch = pytest.importorskip("torch")
    model_mod = _load("model")

    class Fake(torch.nn.Module):
        def __init__(self, vertical):
            super().__init__()
            self.vertical, self.stride = vertical, 4

        def forward(self, x):
            T = (x.shape[2] if self.vertical else x.shape[3]) // 4
            heat = torch.full((x.shape[0], T), -10.0)
            heat[0, 5], heat[0, 6], heat[0, 20] = 3.0, 1.0, 2.0  # slot 6 is not a peak
            cls = torch.zeros(x.shape[0], T, 3)
            cls[0, 5, 1] = cls[0, 20, 2] = 10.0
            reg = torch.zeros(x.shape[0], T, 4)
            reg[0, 5] = torch.tensor([0.25, 0.25, 0.0, 1.0])  # 8 px either side of centre 22, across 0..32
            return heat, cls, reg

    lut = [0x3042, 0x3044, 0x3046]
    for vertical in (False, True):
        exp = model_mod.Exported(Fake(vertical), lut, 24)
        h, w = (480, 32) if vertical else (32, 960)
        codes, boxes, scores = exp(torch.zeros(2, 3, h, w), torch.tensor([[w, h]]))
        assert codes.shape == (2, 24) and boxes.shape == (2, 24, 4) and scores.shape == (2, 24)
        assert codes[0, 0] == 0x3044 and codes[0, 1] == 0x3046            # sorted by score
        assert scores[0, 2] < 1e-3                                           # the non-peak slot is suppressed
        expect = [0, 14, 32, 30] if vertical else [14, 0, 30, 32]
        assert boxes[0, 0].tolist() == pytest.approx(expect, abs=1e-4)
        # boxes follow orig_target_sizes, like the upstream models
        _, boxes2, _ = exp(torch.zeros(1, 3, h, w), torch.tensor([[w * 2, h * 2]]))
        assert boxes2[0, 0].tolist() == pytest.approx([2 * v for v in expect], abs=1e-4)


def test_vocab_class_maps_full_width_forms_to_the_teachers_ascii_classes():
    vocab = {ord("?"): 0, ord("!"): 1, ord("あ"): 2, ord("1"): 3}
    assert data.vocab_class(vocab, "あ") == 2
    assert data.vocab_class(vocab, "？") == 0 and data.vocab_class(vocab, "！") == 1 and data.vocab_class(vocab, "１") == 3
    assert data.vocab_class(vocab, "漢") is None
    assert data.vocab_class(vocab, "…") is None          # NFKC "..." is three characters: no single class


def test_pseudo_lines_are_capped_per_text_and_misread_ones_weighted():
    gen = pytest.importorskip("generate")
    fonts = gen.find_fonts()
    if not fonts:
        pytest.skip("no Japanese fonts")
    vocab = {ord(c): i for i, c in enumerate("あいうかき")}
    line = lambda text, **kw: {"is_vertical": False, "text_ok": True, "bbox": [0, 0, 60, 20],
                               "chars": [{"char": c, "bbox": [i * 20, 0, i * 20 + 20, 20]} for i, c in enumerate(text)]} | kw
    recs = [{"image_path": f"f{i}.png", "lines": [line("あいう", agrees=True)]} for i in range(5)]
    recs.append({"image_path": "g.png", "lines": [line("かき", agrees=False), line("かき", text_ok=False)]})
    kw = dict(corpus=gen.Corpus([(["あいう"], 1.0)]), fonts=fonts, exclude=set(), seed=1)
    plain = data.LineSampler(False, vocab, pseudo=recs, **kw)
    assert len(plain.pseudo_lines) == 6 and plain._pseudo_cum is None           # untrusted text is never used
    capped = data.LineSampler(False, vocab, pseudo=recs, pseudo_max_repeats=2, pseudo_hard_weight=4.0, **kw)
    assert [p for p, _, _ in capped.pseudo_lines] == ["f0.png", "f1.png", "g.png"]
    assert capped._pseudo_cum == [1.0, 2.0, 6.0]                                  # the misread line weighs 4


def test_pseudo_lines_never_include_benchmark_lines():
    gen = pytest.importorskip("generate")
    fonts = gen.find_fonts()
    if not fonts:
        pytest.skip("no Japanese fonts")
    vocab = {ord(c): i for i, c in enumerate("あいうえおかきくけこ?")}
    line = lambda text: {"is_vertical": False, "text_ok": True, "bbox": [0, 0, 60, 20],
                         "chars": [{"char": c, "bbox": [i * 20, 0, i * 20 + 20, 20]} for i, c in enumerate(text)]}
    recs = [{"image_path": "f.png", "lines": [line("あいうえ?"), line("かきくけこ"), line("おか")]}]
    kw = dict(corpus=gen.Corpus([(["あいう"], 1.0)]), fonts=fonts, seed=1, pseudo=recs)
    # a test line, labelled with a full-width "？" and a space: the same text after NFKC, so it's left out;
    # a 2-character benchmark line is too generic to hold back
    sampler = data.LineSampler(False, vocab, exclude={"あいうえ？", "おか"}, **kw)
    assert sorted("".join(c for c, _ in chars) for _, chars, _ in sampler.pseudo_lines) == ["おか", "かきくけこ"]
    # a typewriter effect's half-typed copy of a long test line, and a longer line holding one, are left out too
    recs = [{"image_path": "f.png", "lines": [line("あいうえおかきく"), line("こあいうえおかきくけこか"), line("かきくけこあい")]}]
    sampler = data.LineSampler(False, vocab, exclude={"あいうえおかきくけこ"}, **(kw | {"pseudo": recs}))
    assert ["".join(c for c, _ in chars) for _, chars, _ in sampler.pseudo_lines] == ["かきくけこあい"]

