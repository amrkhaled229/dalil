from __future__ import annotations

import math

import pytest

from dalil.retrieval.bm25 import LADDER, BM25Index, LexicalRetriever

# Synthetic passages written for the tests.
PASSAGES = {
    "who:a#s0c0": "تنتقل الحمى عبر البعوض في المناطق الحارة",
    "who:b#s0c0": "ينتشر السعال في الشتاء بين الأطفال",
    "who:c#s0c0": "يساعد غسل اليدين بالماء والصابون على الوقاية",
}
RUNGS = {system.name: LexicalRetriever(system, PASSAGES) for system in LADDER}


def top(rung: str, query: str) -> str | None:
    return next(iter(RUNGS[rung].search(query)), None)


def test_bm25_matches_the_lucene_formula() -> None:
    index = BM25Index(["d1", "d2"], [["x", "y", "x"], ["y"]], k1=1.2, b=0.75)
    idf_x = math.log(1 + (2 - 1 + 0.5) / (1 + 0.5))
    norm = 1.2 * (1 - 0.75 + 0.75 * 3 / 2)
    assert index.score([["x"]]) == pytest.approx({"d1": idf_x * 2 * 2.2 / (2 + norm)})
    assert set(index.score([["y"]])) == {"d1", "d2"}
    assert index.score([["zzz"]]) == {}


def test_alternatives_score_their_best_match_once() -> None:
    index = BM25Index(["d1", "d2"], [["x", "x2"], ["y"]])
    assert index.score([["x", "x2"]]) == pytest.approx(index.score([["x"]]))


def test_each_rung_adds_its_step() -> None:
    # 2a: "الحمي" (ي for ى) only matches once letters are folded.
    assert top("bm25-1-raw", "الحمي") is None
    assert top("bm25-2a-ortho", "الحمي") == "who:a#s0c0"
    # 2b: the article with an attached و.
    assert top("bm25-2a-ortho", "والحمى") is None
    assert top("bm25-2b-clitics", "والحمى") == "who:a#s0c0"
    # 2c: one typo (ظ for ض) in a word the corpus doesn't have.
    assert top("bm25-2b-clitics", "البعوظ") is None
    assert top("bm25-2c-typo", "البعوظ") == "who:a#s0c0"
    # 2d: the Egyptian word for fever reaches the MSA passage; كحة reaches السعال.
    assert top("bm25-2c-typo", "سخونية") is None
    assert top("bm25-2d-lexicon", "سخونية") == "who:a#s0c0"
    assert top("bm25-2d-lexicon", "كحة") == "who:b#s0c0"


def test_typos_only_expand_unknown_words() -> None:
    rung = RUNGS["bm25-2c-typo"]
    assert rung.query_terms("الشتاء") == [["شتاء"]]  # in the corpus: not a typo
    assert rung.query_terms("بعوظ") == [["بعوظ", "بعوض"]]
