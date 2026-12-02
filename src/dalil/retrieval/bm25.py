"""BM25 over the corpus passages, and the normalisation ladder of experiment E0 (systems 1 and 2a–2d).

Each rung adds one step to the one before, so the benchmark shows what each step is worth on its own:

1. raw: lowercase and split, no Arabic folding;
2a. + orthographic folding (alef, ta marbuta, alef maqsura, hamza seats, diacritics, digits);
2b. + stripping the article and attached و ب ف ك ل, and the -ات plural;
2c. + one-typo expansion: a query word of 4+ letters missing from the corpus vocabulary also matches the
    corpus words one edit away from it;
2d. + the dialect health lexicon (`dalil.text.lexicon`): a query word also matches its MSA equivalents (and
    then isn't treated as a typo).

A query is a list of positions, each with its alternatives; a position scores the best of its alternatives
in each passage, so an expansion adds a way to match and never counts a concept twice. BM25 is the Lucene
variant (k1 = 1.2, b = 0.75, idf = ln(1 + (N − df + 0.5) / (df + 0.5))), not tuned.
"""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from functools import cached_property

from dalil.text import Level, one_edit, tokens
from dalil.text.lexicon import health_synonyms

K1 = 1.2
B = 0.75
TYPO_MIN_LENGTH = 4  # shorter words have too many neighbours one edit away


class BM25Index:
    def __init__(self, doc_ids: Sequence[str], docs: Sequence[Sequence[str]], k1: float = K1, b: float = B):
        if len(doc_ids) != len(docs):
            raise ValueError("one token list per document ID")
        self.doc_ids = list(doc_ids)
        self.k1, self.b = k1, b
        self.lengths = [len(doc) for doc in docs]
        self.avg_length = sum(self.lengths) / len(docs) if docs else 0.0
        self.postings: dict[str, list[tuple[int, int]]] = {}
        for i, doc in enumerate(docs):
            for term, tf in Counter(doc).items():
                self.postings.setdefault(term, []).append((i, tf))
        n = len(docs)
        self.idf = {t: math.log(1 + (n - len(p) + 0.5) / (len(p) + 0.5)) for t, p in self.postings.items()}

    @property
    def vocabulary(self) -> Mapping[str, list[tuple[int, int]]]:
        return self.postings

    def _term_scores(self, term: str) -> dict[int, float]:
        idf = self.idf.get(term)
        if idf is None:
            return {}
        out = {}
        for i, tf in self.postings[term]:
            norm = self.k1 * (1 - self.b + self.b * self.lengths[i] / self.avg_length)
            out[i] = idf * tf * (self.k1 + 1) / (tf + norm)
        return out

    def score(self, query: Sequence[Sequence[str]]) -> dict[str, float]:
        """Scores of every passage matching the query; each position scores its best alternative."""
        totals: dict[int, float] = {}
        for alternatives in query:
            best: dict[int, float] = {}
            for term in dict.fromkeys(alternatives):
                for i, s in self._term_scores(term).items():
                    if s > best.get(i, 0.0):
                        best[i] = s
            for i, s in best.items():
                totals[i] = totals.get(i, 0.0) + s
        return {self.doc_ids[i]: s for i, s in totals.items()}


@dataclass(frozen=True)
class LexicalSystem:
    name: str
    level: Level
    typos: bool = False
    lexicon: bool = False


LADDER = (
    LexicalSystem("bm25-1-raw", Level.RAW),
    LexicalSystem("bm25-2a-ortho", Level.ORTHO),
    LexicalSystem("bm25-2b-clitics", Level.CLITICS),
    LexicalSystem("bm25-2c-typo", Level.CLITICS, typos=True),
    LexicalSystem("bm25-2d-lexicon", Level.CLITICS, typos=True, lexicon=True),
)


class LexicalRetriever:
    """One rung of the ladder over a fixed set of passages."""

    def __init__(self, system: LexicalSystem, passages: Mapping[str, str]) -> None:
        self.system = system
        ids = sorted(passages)
        self.index = BM25Index(ids, [tokens(passages[i], system.level) for i in ids])
        self.synonyms = health_synonyms() if system.lexicon else {}

    @cached_property
    def _by_length(self) -> dict[int, list[str]]:
        out: dict[int, list[str]] = {}
        for term in sorted(self.index.vocabulary):
            out.setdefault(len(term), []).append(term)
        return out

    def _neighbours(self, word: str) -> list[str]:
        near = (t for n in (len(word) - 1, len(word), len(word) + 1) for t in self._by_length.get(n, ()))
        return [t for t in near if t != word and one_edit(word, t)]

    def query_terms(self, query: str) -> list[list[str]]:
        positions = []
        for word in tokens(query, self.system.level):
            # The lexicon expands the word as typed; typo neighbours come from the corpus only, so the two
            # expansions never compound ("عنده" → "عاده" → the menstrual-period words).
            alternatives = [word, *self.synonyms.get(word, ())]
            known = word in self.index.vocabulary or word in self.synonyms
            if self.system.typos and len(word) >= TYPO_MIN_LENGTH and not known:
                alternatives += self._neighbours(word)
            positions.append(list(dict.fromkeys(alternatives)))
        return positions

    def search(self, query: str, k: int = 100) -> dict[str, float]:
        scores = self.index.score(self.query_terms(query))
        top = sorted(scores, key=lambda doc: (-scores[doc], doc))[:k]
        return {doc: scores[doc] for doc in top}
