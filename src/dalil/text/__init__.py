"""Arabic text handling: normalisation and tokenisation for search."""

from dalil.text.normalise import (
    Level,
    normalise,
    normalise_for_search,
    one_edit,
    query_terms,
    stem,
    synonym_index,
    to_western_digits,
    tokens,
)

__all__ = [
    "Level",
    "normalise",
    "normalise_for_search",
    "one_edit",
    "query_terms",
    "stem",
    "synonym_index",
    "to_western_digits",
    "tokens",
]
