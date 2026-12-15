"""Tests for query preparation (spelling, notation, optional LLM rewrite)."""

from collections import Counter

import pytest

from gsas_query import _query

# A small stand-in for the documentation vocabulary.
DOCS = [
    "Equivalence constraints make two parameters refine together. "
    "Equivalence constraints are set in the Constraints tree item. " * 3,
    "A sequential refinement fits each histogram in turn. Sequential fits "
    "use the previous result as a start. " * 3,
    "Calibrate the area detector with a LaB6 standard. The detector "
    "distance and tilt are refined. " * 3,
    "Mustrain describes microstrain broadening. Uiso is the isotropic "
    "displacement parameter. The anharmonic terms are rarely refined. " * 3,
    "Magnetic structures need magnetic moments on the magnetic atoms. " * 3,
    "The parameter list shows each parameter and its refinement flag. " * 3,
]
VOCAB = _query.build_vocabulary(DOCS)


# ── Spelling ─────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("typed, expected", [
    ("equivelance", "equivalence"),   # two substitutions, long word
    ("equivilence", "equivalence"),
    ("sequentail", "sequential"),     # transposition
    ("detecter", "detector"),
    ("mangetic", "magnetic"),
    ("paramter", "parameter"),        # deletion
])
def test_misspellings_are_corrected(typed, expected):
    corrected, corrections = _query.correct_spelling(f"How do I use {typed}?", VOCAB)
    assert corrected == f"How do I use {expected}?"
    assert corrections == [(typed, expected)]


def test_capitalisation_is_kept():
    corrected, _ = _query.correct_spelling("Equivelance constraints", VOCAB)
    assert corrected == "Equivalence constraints"


@pytest.mark.parametrize("question", [
    "How do I refine Mustrain and Uiso?",          # GSAS-II terms in the docs
    "Are anharmonic terms refined?",               # rare but real docs word
    "Use get_LastFitResults on a G2Project",       # identifiers
    "Is LaB6 or CeO2 better for the NIST SRM?",    # acronyms / formulae
    "Which detectors and refining steps?",         # inflections of known words
    "How do I fit on my laptop?",                  # short / unrelated words
])
def test_correct_words_are_left_alone(question):
    corrected, corrections = _query.correct_spelling(question, VOCAB)
    assert corrected == question
    assert corrections == []


def test_empty_vocabulary_changes_nothing():
    assert _query.correct_spelling("equivelance", Counter()) == ("equivelance", [])


def test_edit_distance_counts_transpositions_as_one():
    assert _query.edit_distance("sequentail", "sequential") == 1
    assert _query.edit_distance("equivelance", "equivalence") == 2
    assert _query.edit_distance("abc", "abc") == 0


# ── Notation ─────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("question, labels", [
    ("How do you set a value of f' for an atom?", ["f'"]),
    ("How do you set a value of f′ for an atom?", ["f'"]),
    ("How do you set fprime for an atom?", ["f'"]),
    ("Refine f'' for Fe", ["f''"]),
    ("Refine f″ and f' together", ["f''", "f'"]),
    ("Convert Biso to U(iso)", ["U(iso)", "Biso"]),
    ("What is U_ij?", ["U(ij)"]),
])
def test_notation_is_expanded(question, labels):
    extra, found = _query.expand_notation(question)
    assert found == labels
    assert extra


@pytest.mark.parametrize("question", [
    "How do I refine Uiso and Uij?",          # the documentation's own spelling
    "What does the Rwp value mean?",
    "Press the 'f' key to toggle lines",      # a quoted key, not f'
    "Set the offset for each histogram",
])
def test_plain_text_is_not_expanded(question):
    assert _query.expand_notation(question) == ("", [])


def test_f_double_prime_is_not_also_read_as_f_prime():
    _, found = _query.expand_notation("set f'' only")
    assert found == ["f''"]


# ── prepare_query and optional rewriting ─────────────────────────────────────

def test_prepare_query_combines_steps_and_reports_them():
    p = _query.prepare_query("Set f' with an equivelance constraint", VOCAB)
    assert p.question == "Set f' with an equivalence constraint"
    assert p.search_text.startswith(p.question)
    assert "anomalous dispersion" in p.search_text
    notes = p.notes()
    assert any("equivelance" in n and "equivalence" in n for n in notes)
    assert any("f'" in n for n in notes)


def test_prepare_query_without_changes_has_no_notes():
    p = _query.prepare_query("How do I refine Mustrain?", VOCAB)
    assert p.question == p.search_text == "How do I refine Mustrain?"
    assert p.notes() == []


def test_rewrite_is_added_to_search_text_not_substituted():
    p = _query.prepare_query(
        "How do I tie two atoms together?", VOCAB,
        rewriter=lambda q: "Rewritten query: equivalence constraint between atom parameters\nextra")
    assert p.rewrite == "equivalence constraint between atom parameters"
    assert p.question == "How do I tie two atoms together?"
    assert p.search_text == (
        "How do I tie two atoms together? "
        "equivalence constraint between atom parameters")
    assert any("rewritten" in n for n in p.notes())


def test_failed_rewrite_does_not_block_the_query():
    def broken(_):
        raise RuntimeError("backend down")
    p = _query.prepare_query("How do I refine Mustrain?", VOCAB, rewriter=broken)
    assert p.rewrite == ""
    assert p.search_text == "How do I refine Mustrain?"


def test_rewrite_identical_to_question_is_dropped():
    p = _query.prepare_query("How do I refine Mustrain?", VOCAB,
                             rewriter=lambda q: '"How do I refine Mustrain?"')
    assert p.rewrite == ""


@pytest.mark.parametrize("value, enabled", [
    ("1", True), ("true", True), ("on", True), ("", False), ("0", False)])
def test_rewrite_switch(monkeypatch, value, enabled):
    monkeypatch.setenv("GSAS_QUERY_REWRITE", value)
    assert _query.rewrite_enabled() is enabled


# ── Vocabulary cache ─────────────────────────────────────────────────────────

class FakeCollection:
    def __init__(self, docs):
        self.docs = docs
        self.get_calls = 0

    def count(self):
        return len(self.docs)

    def get(self, include, limit, offset):
        self.get_calls += 1
        return {"documents": self.docs[offset:offset + limit]}


def test_vocabulary_is_cached_and_rebuilt_when_index_changes(tmp_path):
    coll = FakeCollection(["alpha beta", "beta gamma"])
    v1 = _query.load_or_build_vocabulary(coll, tmp_path)
    assert v1["beta"] == 2
    calls = coll.get_calls

    v2 = _query.load_or_build_vocabulary(coll, tmp_path)   # from disk
    assert v2 == v1 and coll.get_calls == calls

    coll.docs.append("delta")                               # index changed
    v3 = _query.load_or_build_vocabulary(coll, tmp_path)
    assert v3["delta"] == 1 and coll.get_calls > calls
