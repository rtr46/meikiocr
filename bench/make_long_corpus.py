# ./bench/make_long_corpus.py
"""
Write a corpus of long lines (joined tools/synth/corpus.txt entries) for the synth-long benchmark set.

Usage:
    python bench/make_long_corpus.py --out bench/data/long-corpus.txt
    python tools/synth/generate.py --out bench/data/synth-long --count 150 --seed 0 --vertical-ratio 0 \\
        --corpus bench/data/long-corpus.txt
"""

import argparse
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--source", type=Path, default=ROOT / "tools" / "synth" / "corpus.txt")
    ap.add_argument("--lines", type=int, default=600)
    ap.add_argument("--min-chars", type=int, default=40)
    ap.add_argument("--max-chars", type=int, default=80)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    src = [l.strip() for l in open(args.source, encoding="utf-8") if l.strip() and not l.startswith("#")]
    rng, out = random.Random(args.seed), []
    while len(out) < args.lines:
        target, text = rng.randint(args.min_chars, args.max_chars), ""
        while len(text) < target:
            text += rng.choice(src)
        out.append(text[:target])
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("\n".join(out) + "\n", encoding="utf-8")
    print(f"wrote {len(out)} lines to {args.out}")


if __name__ == "__main__":
    main()
