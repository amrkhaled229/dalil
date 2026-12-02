from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import pytest

from dalil.data.splits import (
    RATIOS,
    SPLITS,
    SplitError,
    assign_splits,
    check_cluster_names,
    cluster_of,
    leaks,
    load_clusters,
    propose_clusters,
)

BENCHMARK = Path(__file__).parent.parent / "data" / "benchmark"


def _toy_corpus(n: int = 120) -> tuple[dict[str, int], dict[str, list[str]]]:
    sizes = {f"sheet-{i:03d}": 2000 + (i * 7919) % 9000 for i in range(n)}
    ids = sorted(sizes)
    clusters = {"big": ids[:10], "pair-a": ids[10:12], "pair-b": ids[12:14], "trio": ids[14:17]}
    return sizes, clusters


def test_clusters_stay_whole_and_ratios_hold() -> None:
    sizes, clusters = _toy_corpus()
    split_of = assign_splits(sizes, clusters)
    assert set(split_of) == set(sizes)
    assert leaks(split_of, cluster_of(sizes, clusters)) == []
    counts = Counter(split_of.values())
    for split in SPLITS:
        assert abs(counts[split] / len(sizes) - RATIOS[split]) < 0.06


def test_split_is_seeded() -> None:
    sizes, clusters = _toy_corpus()
    assert assign_splits(sizes, clusters, seed=13) == assign_splits(sizes, clusters, seed=13)
    assert assign_splits(sizes, clusters, seed=13) != assign_splits(sizes, clusters, seed=14)


def test_leaks_names_a_cluster_split_across_splits() -> None:
    membership = {"a": "c1", "b": "c1", "c": "c"}
    assert leaks({"a": "train", "b": "test", "c": "dev"}, membership) == ["c1"]
    assert leaks({"a": "test", "b": "test", "c": "dev"}, membership) == []


def test_cluster_errors() -> None:
    with pytest.raises(SplitError, match="not in the corpus"):
        cluster_of(["a"], {"x": ["a", "zzz"]})
    with pytest.raises(SplitError, match="two clusters"):
        cluster_of(["a", "b"], {"x": ["a"], "y": ["a", "b"]})
    with pytest.raises(SplitError, match="lowercase"):
        check_cluster_names({"Bad Name": ["a"]})


def test_propose_groups_shared_topic_words_not_generic_ones() -> None:
    titles = {
        "hepatitis-a": "التهاب الكبد A",
        "hepatitis-b": "التهاب الكبد B",
        "oral-health": "صحة الفم",
        "mental-health-at-work": "الصحة النفسية في العمل",
        "malaria": "الملاريا",
    }
    assert propose_clusters(titles) == [["hepatitis-a", "hepatitis-b"]]


# --- the released split --------------------------------------------------------------------------------


def _released() -> tuple[dict[str, int], dict[str, list[str]], dict[str, dict[str, str]]]:
    rows = [json.loads(line) for line in (BENCHMARK / "corpus_sheets.jsonl").read_text().splitlines()]
    sizes = {row["sheet_id"]: int(row["n_chars"]) for row in rows}
    clusters = load_clusters(BENCHMARK / "sheet_clusters.json")
    sheets = json.loads((BENCHMARK / "splits.json").read_text())["sheets"]
    return sizes, clusters, sheets


def test_released_split_has_no_leakage() -> None:
    sizes, clusters, sheets = _released()
    manifest = (BENCHMARK / "corpus_manifest.jsonl").read_text().splitlines()
    manifest_ids = {json.loads(line)["sheet_id"] for line in manifest}
    assert set(sheets) == set(sizes) == manifest_ids  # every sheet, exactly once
    assert {v["split"] for v in sheets.values()} <= set(SPLITS)
    by_cluster: dict[str, set[str]] = {}
    for info in sheets.values():
        by_cluster.setdefault(info["cluster"], set()).add(info["split"])
    assert [c for c, splits in by_cluster.items() if len(splits) > 1] == []
    for name, members in clusters.items():
        assert {sheets[m]["cluster"] for m in members} == {name}


def test_released_split_is_reproducible() -> None:
    sizes, clusters, sheets = _released()
    assert assign_splits(sizes, clusters) == {s: info["split"] for s, info in sheets.items()}
