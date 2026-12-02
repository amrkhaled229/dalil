"""Arabic text normalisation for search.

A character-for-character port of two TypeScript originals by the same author, in the ForgeIt3D repo:

* `normalise`, `stem`, `one_edit` and `query_terms` from `apps/web/src/lib/search.ts`, the shop search
  that forgives letter variants, the definite article and one typo;
* `normalise_for_search` and `to_western_digits` from `packages/domain/src/text.ts`.

`tests/test_normalise_parity.py` checks each one against golden outputs produced by running the originals
under Node (`make fixtures`), so any drift from them fails the tests. The one known difference: `one_edit`
counts characters (code points) where JavaScript counts UTF-16 units, so the two disagree only on characters
outside the Basic Multilingual Plane, such as emoji, which never reach it after `normalise`.

`tokens` builds the retrieval ablation ladder on top. Each `Level` adds one step, so the benchmark can show
what each step is worth on its own.
"""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Iterable, Mapping, Sequence
from enum import StrEnum

# --- text.ts -------------------------------------------------------------------------------------------

_ARABIC_INDIC = "٠١٢٣٤٥٦٧٨٩"
_PERSIAN = "۰۱۲۳۴۵۶۷۸۹"
_TO_WESTERN = str.maketrans({d: str(i) for digits in (_ARABIC_INDIC, _PERSIAN) for i, d in enumerate(digits)})

# Harakat and other marks U+064B-U+065F, the dagger alif U+0670, and Quranic annotation marks U+06D6-U+06ED.
_TEXT_DIACRITICS = re.compile("[ً-ٰٟۖ-ۭ]")

# JavaScript's `\s` and `String.prototype.trim()` use this set, which differs from Python's `str.isspace()`:
# it includes U+FEFF and excludes U+001C-U+001F and U+0085.
_JS_WHITESPACE = "\t\n\v\f\r   " + "".join(chr(c) for c in range(0x2000, 0x200B)) + "    　﻿"
_JS_WHITESPACE_RUN = re.compile(f"[{re.escape(_JS_WHITESPACE)}]+")


def to_western_digits(text: str) -> str:
    """Arabic-Indic (٠-٩) and Persian (۰-۹) digits become 0-9; everything else is unchanged."""
    return text.translate(_TO_WESTERN)


def normalise_for_search(text: str) -> str:
    """Fold text so "أحمد", "احمد" and "إحمد" match, as do "مكتبة" and "مكتبه" (port of `normaliseForSearch`).

    Folds digits, applies NFKC, drops diacritics and tatweel, folds alef, ta marbuta, alef maqsura and hamza
    seats, lowercases Latin and collapses whitespace. Punctuation is kept.
    """
    s = unicodedata.normalize("NFKC", to_western_digits(text))
    s = _TEXT_DIACRITICS.sub("", s)
    s = s.replace("ـ", "")  # tatweel
    s = re.sub("[أإآٱ]", "ا", s)
    s = s.replace("ة", "ه").replace("ى", "ي").replace("ؤ", "و").replace("ئ", "ي")
    s = s.lower()
    return _JS_WHITESPACE_RUN.sub(" ", s).strip(_JS_WHITESPACE)


# --- search.ts -----------------------------------------------------------------------------------------

_LATIN_COMBINING = re.compile("[̀-ͯ]")
# Harakat and other marks U+064B-U+065F, the dagger alif U+0670 and tatweel U+0640.
_SEARCH_DIACRITICS = re.compile("[ً-ٰٟـ]")
_ALEF_VARIANTS = re.compile("[أإآٱ]")

_ARABIC_WORD = re.compile("[؀-ۿ]+")
_LATIN_WORD = re.compile("[a-z]+")
_ARTICLE = re.compile("^(?:وال|بال|فال|كال|لل|ال)")
_LATIN_ES_PLURAL = re.compile("(?:x|s|ch|sh)es$")


def _words_only(text: str, keep: str) -> str:
    """Every run of characters whose Unicode category does not start with a letter in `keep` becomes one
    space. With keep="LN" this is JavaScript's `replace(/[^\\p{L}\\p{N}]+/gu, ' ')`."""
    out: list[str] = []
    in_gap = False
    for ch in text:
        if unicodedata.category(ch)[0] in keep:
            out.append(ch)
            in_gap = False
        elif not in_gap:
            out.append(" ")
            in_gap = True
    return "".join(out)


def normalise(text: str) -> str:
    """Lower case, no accents, one form per Arabic letter, punctuation as spaces (port of `normalise`).

    Arabic-Indic digits are kept as they are; `tokens` folds them.
    """
    s = unicodedata.normalize("NFKD", text.lower())
    s = _LATIN_COMBINING.sub("", s)
    s = _SEARCH_DIACRITICS.sub("", s)
    s = _ALEF_VARIANTS.sub("ا", s)
    s = s.replace("ة", "ه").replace("ى", "ي").replace("ؤ", "و").replace("ئ", "ي")
    return _words_only(s, "LN").strip(" ")


def stem(word: str) -> str:
    """Strip the article, alone or after و ب ف ك (or the لل of ل + ال), and the regular -ات plural, from an
    Arabic word longer than four letters; strip regular English plurals. Other words are unchanged.

    "السيارة" → "سيارة", "للمريض" → "مريض", "التطعيمات" → "تطعيم", "boxes" → "box".
    Broken Arabic plurals don't follow a suffix, so they are left alone.
    """
    if _ARABIC_WORD.fullmatch(word) and len(word) > 4:
        bare = _ARTICLE.sub("", word, count=1)
        return bare[:-2] if len(bare) > 4 and bare.endswith("ات") else bare
    if _LATIN_WORD.fullmatch(word) and len(word) > 4:
        if word.endswith("ies"):
            return word[:-3] + "y"
        if word.endswith("es") and _LATIN_ES_PLURAL.search(word):
            return word[:-2]
        if word.endswith("s") and not word.endswith("ss"):
            return word[:-1]
    return word


def one_edit(a: str, b: str) -> bool:
    """True when `a` and `b` differ by at most one inserted, removed or changed character."""
    if abs(len(a) - len(b)) > 1:
        return False
    i = j = edits = 0
    while i < len(a) and j < len(b):
        if a[i] == b[j]:
            i += 1
            j += 1
            continue
        edits += 1
        if edits > 1:
            return False
        if len(a) > len(b):
            i += 1
        elif len(a) < len(b):
            j += 1
        else:
            i += 1
            j += 1
    return edits + (len(a) - i) + (len(b) - j) <= 1


SynonymIndex = Mapping[str, Sequence[str]]


def synonym_index(groups: Iterable[Sequence[str]]) -> dict[str, tuple[str, ...]]:
    """Map each word to the normalised, stemmed words of its group, so typing any of them searches for all.

    A word belongs to one group; if it appears in two, the later group wins (as in the original).
    """
    index: dict[str, tuple[str, ...]] = {}
    for group in groups:
        terms = tuple(dict.fromkeys(stem(normalise(word)) for word in group))
        for term in terms:
            index[term] = terms
    return index


def query_terms(query: str, synonyms: SynonymIndex | None = None) -> list[list[str]]:
    """Each word typed, normalised and stemmed, with the other words that mean the same thing (port of
    `queryTerms`). Any of a word's alternatives may match."""
    index = synonyms or {}
    terms = [stem(word) for word in normalise(query).split(" ") if word]
    return [list(index.get(term, (term,))) for term in terms]


# --- retrieval ablation ladder -------------------------------------------------------------------------


class Level(StrEnum):
    """How much normalisation `tokens` applies. Each level adds one step to the one before."""

    RAW = "raw"
    """Lowercase and split on anything that isn't a letter, mark or digit. No Arabic folding."""
    ORTHO = "ortho"
    """Plus orthographic folding (`normalise`) and Western digits."""
    CLITICS = "clitics"
    """Plus stripping the article with its attached و ب ف ك ل, and the -ات plural (`stem`)."""


def tokens(text: str, level: Level = Level.CLITICS) -> list[str]:
    """Split text into search tokens at the given normalisation level."""
    if level is Level.RAW:
        # Marks stay inside words, so "مُسْتَشْفَى" stays one (unfolded) token.
        return _words_only(text.lower(), "LNM").split()
    words = to_western_digits(normalise(text)).split()
    return [stem(word) for word in words] if level is Level.CLITICS else words
