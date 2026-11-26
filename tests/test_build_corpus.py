# ./tests/test_build_corpus.py
"""Tests for the subtitle cleaning in tools/synth/build_corpus.py."""

import pytest

from build_corpus import clean_subtitle_text, keep_line, subtitle_cues, to_fullwidth_katakana


@pytest.mark.parametrize("raw,expected", [
    (r"{\an8}{\i1}ここは危険だ{\i0}", ["ここは危険だ"]),           # ASS override tags
    ("<i>待って！</i>", ["待って！"]),                              # HTML tags
    (r"思い出したの？\Nええ　少しだけ", ["思い出したの？", "ええ　少しだけ"]),  # \N splits lines
    ("勇者(ゆうしゃ)よ　来たか", ["勇者よ　来たか"]),                # furigana after kanji
    ("（アリス）おはよう", ["おはよう"]),                           # speaker name
    ("（ため息）", []),                                          # only a sound note
    ("ｱｲﾃﾑを手に入れた", ["アイテムを手に入れた"]),                  # half-width katakana
    ("ああ 送るとも", ["ああ　送るとも"]),                           # ASCII space -> full-width
    ("－そうだね♪", ["そうだね"]),                                # edge dashes and notes
    ("＜かといって断っても", ["かといって断っても"]),                   # narration marker
    ("你好，我是中国人", []),                                     # Chinese line (no kana)
    ("OK、行こう", []),                                          # Latin letters
    ("あ", []),                                                 # too short
])
def test_clean_subtitle_text(raw, expected):
    assert clean_subtitle_text(raw) == expected


def test_fullwidth_katakana_keeps_voicing_marks():
    assert to_fullwidth_katakana("ｶﾞﾝﾀﾞﾑ!") == "ガンダム!"


def test_keep_line_length_bounds():
    assert keep_line("はい")
    assert not keep_line("あ" * 41)


def test_subtitle_cues_srt_and_ass(tmp_path):
    srt = tmp_path / "a.srt"
    srt.write_text("1\n00:00:01,000 --> 00:00:02,000\nこんにちは\n二行目\n\n"
                   "2\n00:00:03,000 --> 00:00:04,000\nさようなら\n", encoding="cp932")
    assert subtitle_cues(srt) == ["こんにちは\n二行目", "さようなら"]
    ass = tmp_path / "a.ass"
    ass.write_text("[Events]\nDialogue: 0,0:00:01.00,0:00:02.00,Default,,0,0,0,,行くぞ, みんな\n",
                   encoding="utf-8-sig")
    assert subtitle_cues(ass) == ["行くぞ, みんな"]
