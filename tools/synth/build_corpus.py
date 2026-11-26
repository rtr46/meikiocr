# ./tools/synth/build_corpus.py
"""
Build text corpora for the synthetic data generator from Japanese subtitles and JMdict.

Usage:
    python tools/synth/build_corpus.py --subs tools/synth/corpus/kitsunekko/subtitles \
        --jmdict tools/synth/jmdict.sqlite --out tools/synth/corpus

Writes (one text line per line, UTF-8):
    <out>/dialogue.txt   cleaned subtitle lines: game-dialogue-like sentences
    <out>/words.txt      JMdict words, alone or in short menu-like groups, plus
                         lines that make sure every graded kanji appears

Subtitle cleaning (clean_subtitle_text): ASS override tags and HTML tags are
removed, lines are split at \\N and newlines, furigana in parentheses after kanji
is dropped, other parenthesized notes (speaker names, sounds) are removed,
half-width katakana becomes full-width, and ASCII spaces become full-width.
A line is kept when it is 2-40 characters, contains kana (this drops Chinese
lines of bilingual subtitles), has no Latin letters, and is almost entirely
Japanese script and punctuation.

Inputs are read only; subtitles are untrusted text and are never executed.
"""

import argparse
import json
import random
import re
import sqlite3
import sys
import unicodedata
from collections import Counter
from pathlib import Path

SUB_EXTS = {".srt", ".ass", ".ssa", ".vtt"}
MIN_LEN, MAX_LEN = 2, 40

KANA = re.compile(r"[ぁ-ゟァ-ヿ]")
KANJI = "一-鿿㐀-䶿々〆ヶ"  # incl. 々 〆 ヶ
JAPANESE_CHAR = re.compile(
    r"[　-〿ぁ-ゟ゠-ヿ" + KANJI + r"！-ﾟ…‥〜～0-9！？、。・ー]"
)
ASS_TAG = re.compile(r"\{[^}]*\}")
HTML_TAG = re.compile(r"<[^>]*>")
FURIGANA = re.compile(r"([" + KANJI + r"])[（(][ぁ-ゟァ-ヿー]+[)）]")
PAREN = re.compile(r"（[^）]*）|\([^)]*\)|［[^］]*］|\[[^\]]*\]")
EDGE_JUNK = " 　\t-‐－–—→♪♫♬☆★※<>＜＞〈〉《》｟｠・"
TIMESTAMP = re.compile(r"\d+:\d+[:.,]\d+")


def to_fullwidth_katakana(text):
    """Half-width katakana (and its voicing marks) to full-width; everything else unchanged."""
    out, buf = [], []
    for ch in text:
        if "｡" <= ch <= "ﾟ":
            buf.append(ch)
            continue
        if buf:
            out.append(unicodedata.normalize("NFKC", "".join(buf)))
            buf = []
        out.append(ch)
    if buf:
        out.append(unicodedata.normalize("NFKC", "".join(buf)))
    return "".join(out)


def clean_subtitle_text(text):
    """One subtitle cue's text → the cleaned lines worth keeping (possibly none)."""
    text = ASS_TAG.sub("", text)
    text = HTML_TAG.sub("", text)
    text = text.replace("\\N", "\n").replace("\\n", "\n").replace("\\h", " ")
    lines = []
    for piece in text.splitlines():
        piece = FURIGANA.sub(r"\1", piece)
        piece = PAREN.sub("", piece)
        piece = to_fullwidth_katakana(piece)
        piece = re.sub(r"[ \t]+", "　", piece.strip(EDGE_JUNK))
        piece = re.sub("　{2,}", "　", piece)
        if keep_line(piece):
            lines.append(piece)
    return lines


def keep_line(line):
    if not (MIN_LEN <= len(line) <= MAX_LEN):
        return False
    if not KANA.search(line) or re.search(r"[A-Za-zＡ-Ｚａ-ｚ]", line):
        return False
    japanese = sum(1 for ch in line if JAPANESE_CHAR.match(ch))
    return japanese / len(line) >= 0.95


def decode(data):
    for bom, enc in ((b"\xef\xbb\xbf", "utf-8-sig"), (b"\xff\xfe", "utf-16"), (b"\xfe\xff", "utf-16")):
        if data.startswith(bom):
            return data.decode(enc, errors="replace")
    for enc in ("utf-8", "cp932", "euc-jp"):
        try:
            return data.decode(enc)
        except UnicodeDecodeError:
            pass
    return None


def subtitle_cues(path):
    """The text of every cue in an .srt/.vtt/.ass/.ssa file."""
    text = decode(path.read_bytes())
    if text is None:
        return []
    if path.suffix.lower() in (".ass", ".ssa"):
        return [line.split(",", 9)[9] for line in text.splitlines()
                if line.startswith("Dialogue:") and line.count(",") >= 9]
    cues, cur = [], []
    for line in text.splitlines():
        s = line.strip()
        if not s:
            if cur:
                cues.append("\n".join(cur))
                cur = []
        elif s.isdigit() or "-->" in s or s == "WEBVTT" or (TIMESTAMP.match(s) and len(s) < 40):
            continue
        else:
            cur.append(s)
    if cur:
        cues.append("\n".join(cur))
    return cues


def build_dialogue(subs_dir):
    seen, lines, files = set(), [], 0
    for path in sorted(Path(subs_dir).rglob("*")):
        if path.suffix.lower() not in SUB_EXTS or not path.is_file():
            continue
        files += 1
        for cue in subtitle_cues(path):
            for line in clean_subtitle_text(cue):
                if line not in seen:
                    seen.add(line)
                    lines.append(line)
    return lines, files


# --- JMdict ---------------------------------------------------------------------

COMMON_TAGS = {"news1", "ichi1", "spec1", "spec2", "gai1", "news2"}
RARE_TAGS = {"rK", "sK", "sk", "ik", "iK", "ok", "oK"}


def jmdict_words(db_path):
    """(common, all_words): written forms, common ones marked by JMdict's priority tags."""
    con = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    common, everything = [], []
    for kanji, kana in con.execute("select kanji, kana from entries"):
        forms = json.loads(kanji) if kanji else json.loads(kana)
        for f in forms:
            tags = set(f.get("tags", []))
            w = f["written"]
            if tags & RARE_TAGS or not (1 <= len(w) <= 12) or re.search(r"[A-Za-z0-9]", w):
                continue
            everything.append(w)
            if tags & COMMON_TAGS or any(t.startswith("nf") for t in tags):
                common.append(w)
    graded = [lit for (lit,) in con.execute(
        "select literal from kanji where json_extract(misc, '$.grade') is not null")]
    return common, everything, graded


def build_words(db_path, count, seed):
    """Menu/item-name-like lines from JMdict, plus coverage lines for every graded kanji."""
    rng = random.Random(seed)
    common, everything, graded = jmdict_words(db_path)
    seps = ["", "　", "・", "　　"]
    lines = set()
    while len(lines) < count:
        n = rng.choice([1, 1, 1, 2, 2, 3, 4])
        pool = common if rng.random() < 0.9 else everything
        sep = rng.choice(seps) if n > 1 else ""
        line = sep.join(rng.choice(pool) for _ in range(n))
        if MIN_LEN <= len(line) <= MAX_LEN:
            lines.add(line)
    # make sure each graded kanji (jōyō + jinmeiyō) shows up at least twice
    by_kanji = {}
    for w in everything:
        for ch in set(w):
            by_kanji.setdefault(ch, []).append(w)
    have = Counter(ch for line in lines for ch in line)
    for k in graded:
        words = by_kanji.get(k)
        for _ in range(max(0, 2 - have[k])):
            if words:
                lines.add(rng.choice(words) if len(words) > 1 else words[0])
            else:
                lines.add(k)
    return sorted(lines)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--subs", help="Directory searched recursively for .srt/.ass/.ssa/.vtt")
    ap.add_argument("--jmdict", help="JMdict SQLite (entries + kanji tables)")
    ap.add_argument("--out", required=True, help="Output directory")
    ap.add_argument("--words", type=int, default=30000, help="Number of JMdict word lines")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
        sys.stdout.reconfigure(encoding="utf-8")

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if args.subs:
        lines, files = build_dialogue(args.subs)
        (out / "dialogue.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
        chars = Counter(ch for line in lines for ch in line)
        print(f"dialogue.txt: {len(lines)} lines from {files} subtitle files, {len(chars)} distinct characters")
    if args.jmdict:
        words = build_words(args.jmdict, args.words, args.seed)
        (out / "words.txt").write_text("\n".join(words) + "\n", encoding="utf-8")
        print(f"words.txt: {len(words)} lines")


if __name__ == "__main__":
    main()
