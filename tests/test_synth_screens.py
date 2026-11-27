# ./tests/test_synth_screens.py
import random

from screens import _spaced_row


class _Font:
    """Stand-in for a PIL font: every character is 10 px wide."""

    def getlength(self, text):
        return 10.0 * len(text)


def test_spaced_row_splits_at_spaces_and_keeps_items_apart():
    row = _spaced_row(random.Random(0), _Font(), 10, "はい　いいえ　戻る", 1000, min_gap=2.0)
    assert [t for t, _, _ in row] == ["はい", "いいえ", "戻る"]
    for (t, dx, icon), (_, nx, _) in zip(row, row[1:]):
        assert icon is None
        assert nx - (dx + 10 * len(t)) >= 2.0 * 10 - 1


def test_icon_rows_put_an_icon_just_before_each_item():
    for seed in range(50):
        row = _spaced_row(random.Random(seed), _Font(), 10, "AUTO SKIP LOG", 1000, min_gap=2.0, icons=True)
        assert row is not None
        prev_end = None
        for t, dx, icon in row:
            assert icon is not None
            assert icon + 10 <= dx <= icon + 10 + 0.35 * 10 + 1  # the icon cell, then a small gap
            if prev_end is not None:
                assert 0.3 * 10 - 1 <= icon - prev_end <= 1.5 * 10 + 1  # closer than plain spaced items
            prev_end = dx + 10 * len(t)


def test_rows_that_dont_fit_are_cut_or_dropped():
    assert _spaced_row(random.Random(0), _Font(), 10, "ああああ いいいい", 50) is None
    row = _spaced_row(random.Random(0), _Font(), 10, "あ い う え お か", 120, min_gap=1.5)
    assert all(dx + 10 <= 120 for _, dx, _ in row)
