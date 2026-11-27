# ./tests/test_synth_latin.py
import random

from latin import BANNED, latin_text


def test_never_produces_characters_outside_the_vocabulary():
    rng = random.Random(0)
    for _ in range(2000):
        t = latin_text(rng, rng.choice([None, "記事を編集している"]))
        assert not BANNED & set(t)


def test_mixes_latin_into_japanese():
    rng = random.Random(1)
    mixed = [t for t in (latin_text(rng, "記事を編集している") for _ in range(500))
             if any(ord(c) > 0x3000 for c in t) and any(c.isascii() and c.isalpha() for c in t)]
    assert len(mixed) > 50


def test_is_deterministic_for_a_seed():
    assert [latin_text(random.Random(5)) for _ in range(3)] == [latin_text(random.Random(5)) for _ in range(3)]
