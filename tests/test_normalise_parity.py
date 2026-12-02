"""The Python normaliser must match the TypeScript originals exactly.

Golden outputs come from running the originals under Node (`make fixtures`); see the fixture's `meta` for
the source commit. If an input is added to normaliser_inputs.json, regenerate the golden file.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from dalil.text import (
    normalise,
    normalise_for_search,
    one_edit,
    query_terms,
    stem,
    synonym_index,
    to_western_digits,
)

FIXTURES = Path(__file__).parent / "fixtures"
GOLDEN = json.loads((FIXTURES / "normaliser_golden.json").read_text(encoding="utf-8"))
INPUTS = json.loads((FIXTURES / "normaliser_inputs.json").read_text(encoding="utf-8"))


def test_golden_file_is_current_with_inputs() -> None:
    assert [row["input"] for row in GOLDEN["texts"]] == INPUTS["texts"]
    assert [row["input"] for row in GOLDEN["stem"]] == INPUTS["words"]
    assert [[row["a"], row["b"]] for row in GOLDEN["oneEdit"]] == INPUTS["pairs"]
    assert [row["input"] for row in GOLDEN["queryTerms"]] == INPUTS["queries"]


def test_golden_file_came_from_committed_sources() -> None:
    assert GOLDEN["meta"]["source_files_modified"] is False


@pytest.mark.parametrize("row", GOLDEN["texts"], ids=lambda row: ascii(row["input"])[:40])
def test_normalise(row: dict[str, str]) -> None:
    assert normalise(row["input"]) == row["normalise"]


@pytest.mark.parametrize("row", GOLDEN["texts"], ids=lambda row: ascii(row["input"])[:40])
def test_normalise_for_search(row: dict[str, str]) -> None:
    assert normalise_for_search(row["input"]) == row["normaliseForSearch"]


@pytest.mark.parametrize("row", GOLDEN["texts"], ids=lambda row: ascii(row["input"])[:40])
def test_to_western_digits(row: dict[str, str]) -> None:
    assert to_western_digits(row["input"]) == row["toWesternDigits"]


@pytest.mark.parametrize("row", GOLDEN["stem"], ids=lambda row: ascii(row["input"])[:40])
def test_stem(row: dict[str, str]) -> None:
    assert stem(row["input"]) == row["output"]


@pytest.mark.parametrize("row", GOLDEN["oneEdit"], ids=lambda row: ascii(f"{row['a']}|{row['b']}")[:40])
def test_one_edit(row: dict[str, object]) -> None:
    assert one_edit(row["a"], row["b"]) is row["output"]


@pytest.mark.parametrize("row", GOLDEN["queryTerms"], ids=lambda row: ascii(row["input"])[:40])
def test_query_terms_with_the_shop_synonyms(row: dict[str, object]) -> None:
    index = synonym_index(GOLDEN["synonyms"])
    assert query_terms(row["input"], index) == row["output"]
