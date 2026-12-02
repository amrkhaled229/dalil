"""Behaviour of the normaliser and the retrieval ablation ladder on health-domain text."""

from __future__ import annotations

import pytest

from dalil.text import Level, one_edit, query_terms, synonym_index, tokens


def test_raw_keeps_marks_inside_words_and_folds_nothing() -> None:
    assert tokens("مُسْتَشْفَى، أحمد!", Level.RAW) == ["مُسْتَشْفَى", "أحمد"]


def test_ortho_folds_letter_variants_diacritics_and_digits() -> None:
    assert tokens("مُسْتَشْفَى أحمد ١٢ مرة", Level.ORTHO) == ["مستشفي", "احمد", "12", "مره"]


def test_clitics_strips_the_article_and_attached_particles() -> None:
    assert tokens("بالمستشفى والتطعيمات للمريض", Level.CLITICS) == ["مستشفي", "تطعيم", "مريض"]


def test_each_level_only_adds_a_step() -> None:
    text = "الحُمّى"
    assert tokens(text, Level.RAW) == ["الحُمّى"]
    assert tokens(text, Level.ORTHO) == ["الحمي"]
    assert tokens(text, Level.CLITICS) == ["حمي"]


def test_short_words_keep_their_article() -> None:
    # Only words longer than four letters lose "ال", so "الدم" (the blood) stays whole.
    assert tokens("الدم", Level.CLITICS) == ["الدم"]


@pytest.mark.parametrize(("a", "b"), [("سخونيه", "سخونية"), ("اسهال", "إسهال"), ("ضغط", "ضغظ")])
def test_one_edit_accepts_single_typos(a: str, b: str) -> None:
    assert one_edit(a, b)


def test_one_edit_rejects_transpositions() -> None:
    # A swapped pair is two edits, as in the original.
    assert not one_edit("سخونية", "سخنوية")


def test_one_edit_counts_characters_not_utf16_units() -> None:
    # The one documented difference from the JavaScript original, which counts an emoji as two units.
    assert one_edit("🤒a", "🤒b")


def test_synonym_groups_make_any_member_find_all() -> None:
    index = synonym_index([["حمى", "سخونية", "سخونة", "حرارة"]])
    assert query_terms("عندي سخونية", index) == [["عندي"], ["حمي", "سخونيه", "سخونه", "حراره"]]


def test_query_terms_without_synonyms() -> None:
    assert query_terms("بطني بتوجعني") == [["بطني"], ["بتوجعني"]]


@pytest.mark.parametrize("level", list(Level))
def test_empty_and_punctuation_only_text_has_no_tokens(level: Level) -> None:
    assert tokens("", level) == []
    assert tokens(" ؟!، ", level) == []
