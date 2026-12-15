"""Tests for chunk_text: size, overlap and word boundaries."""

import random
import re

import pytest

from gsas_query.ingest import chunk_text


def words(n, seed=0):
    rng = random.Random(seed)
    vocab = ["peak", "area", "position", "Gaussian", "Lorentzian", "width",
             "refinement", "histogram", "parameter", "constraint", "strain"]
    return " ".join(rng.choice(vocab) for _ in range(n))


def test_short_text_is_one_chunk():
    assert chunk_text("A short paragraph.") == ["A short paragraph."]
    assert chunk_text("   ") == []


@pytest.mark.parametrize("seed", range(5))
def test_chunks_start_and_end_on_word_boundaries(seed):
    text = words(800, seed)            # no sentence boundaries at all
    tokens = set(text.split())
    chunks = chunk_text(text, max_chars=300, overlap=60)
    assert len(chunks) > 3
    for c in chunks:
        assert len(c) <= 300
        first, last = c.split()[0], c.split()[-1]
        assert first in tokens, f"chunk starts mid-word: {c[:30]!r}"
        assert last in tokens, f"chunk ends mid-word: {c[-30:]!r}"


def test_tail_of_a_word_never_starts_a_chunk():
    # The case that produced a chunk beginning "ea,sig,gam]" from "area".
    text = ("Peak list. " * 40 + "Each entry is [pos,area,sig,gam] "
            "(position, peak area, Gaussian width, Lorentzian width). " * 20)
    for c in chunk_text(text, max_chars=200, overlap=50):
        assert not re.match(r"ea\b", c)
        assert c.split()[0] in set(text.split())


def test_prefers_sentence_boundaries():
    sentence = "This sentence is about forty characters. "
    chunks = chunk_text(sentence * 50, max_chars=200, overlap=40)
    assert all(c.endswith(".") for c in chunks[:-1])


def test_consecutive_chunks_overlap():
    text = words(600, 1)
    chunks = chunk_text(text, max_chars=300, overlap=80)
    for a, b in zip(chunks, chunks[1:]):
        # the start of each chunk repeats text from the end of the previous one
        assert b.split()[0] in a.split()[-20:]


def test_all_text_is_covered():
    text = words(700, 2)
    chunks = chunk_text(text, max_chars=250, overlap=50)
    covered = set()
    for c in chunks:
        covered.update(c.split())
    assert covered == set(text.split())
    assert chunks[0].split()[0] == text.split()[0]
    assert chunks[-1].split()[-1] == text.split()[-1]


def test_very_long_word_does_not_loop_forever():
    text = "x" * 2000 + " end"
    chunks = chunk_text(text, max_chars=300, overlap=50)
    assert chunks and chunks[-1].endswith("end")
