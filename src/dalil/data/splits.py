"""Split the corpus by sheet, keeping related sheets together, so no topic leaks between train, dev and test.

Related sheets (all the hepatitis sheets, the contraception sheets, ...) form a cluster, and a cluster goes
to one split whole. `propose_clusters` suggests candidates from the slugs and titles; the reviewed clusters
live in `data/benchmark/sheet_clusters.json`, and `assign_splits` turns them into a seeded split, stratified
by sheet length so each split gets short and long sheets alike. Everything here reads released files only
(IDs and sizes, no WHO text), so anyone can reproduce the split.
"""

from __future__ import annotations

import json
import random
import re
from collections.abc import Iterable, Mapping
from pathlib import Path

from dalil.text import normalise

SPLITS = ("train", "dev", "test")
RATIOS = {"train": 0.55, "dev": 0.15, "test": 0.30}
SEED = 13
N_STRATA = 4

# Slug words that say nothing about the topic, so sharing one doesn't make two sheets related.
_GENERIC_SLUG_WORDS = frozenset(
    {
        *("and", "of", "the", "in", "to", "by", "for", "on", "at", "with", "who", "its", "their", "our"),
        *("health", "disease", "diseases", "infection", "infections", "virus", "syndrome", "condition"),
        *("conditions", "care", "services", "human", "type", "years", "new", "reducing", "response"),
        *("strengthening", "effects", "safety", "non"),
    }
)
_TRIGRAM_MIN_SIMILARITY = 0.45


class SplitError(ValueError):
    """The clusters or the split don't fit the corpus."""


class _UnionFind:
    def __init__(self, items: Iterable[str]) -> None:
        self.parent = {item: item for item in items}

    def find(self, item: str) -> str:
        while self.parent[item] != item:
            self.parent[item] = self.parent[self.parent[item]]
            item = self.parent[item]
        return item

    def union(self, a: str, b: str) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[max(ra, rb)] = min(ra, rb)

    def groups(self) -> list[list[str]]:
        out: dict[str, list[str]] = {}
        for item in self.parent:
            out.setdefault(self.find(item), []).append(item)
        return sorted(sorted(group) for group in out.values())


def _slug_words(sheet_id: str) -> set[str]:
    return {w for w in sheet_id.split("-") if len(w) > 2 and w not in _GENERIC_SLUG_WORDS}


def _trigrams(title: str) -> set[str]:
    text = f" {normalise(title)} "
    return {text[i : i + 3] for i in range(len(text) - 2)}


def _jaccard(a: set[str], b: set[str]) -> float:
    return len(a & b) / len(a | b) if a and b else 0.0


def propose_clusters(
    titles: Mapping[str, str], min_similarity: float = _TRIGRAM_MIN_SIMILARITY
) -> list[list[str]]:
    """Candidate clusters (two or more sheets): sheets whose slugs share a topic word, or whose normalised
    titles share enough character trigrams. A starting point for review, not the final clusters."""
    ids = sorted(titles)
    groups = _UnionFind(ids)
    words = {i: _slug_words(i) for i in ids}
    grams = {i: _trigrams(titles[i]) for i in ids}
    for n, a in enumerate(ids):
        for b in ids[n + 1 :]:
            if words[a] & words[b] or _jaccard(grams[a], grams[b]) >= min_similarity:
                groups.union(a, b)
    return [group for group in groups.groups() if len(group) > 1]


def load_clusters(path: Path) -> dict[str, list[str]]:
    """The reviewed clusters: cluster name → sheet IDs. Sheets in no cluster are clusters of one."""
    data = json.loads(path.read_text(encoding="utf-8"))
    return {str(name): [str(s) for s in members] for name, members in data["clusters"].items()}


def cluster_of(sheet_ids: Iterable[str], clusters: Mapping[str, list[str]]) -> dict[str, str]:
    """Each sheet's cluster name (its own ID if it is in no cluster). Raises SplitError if a cluster names an
    unknown sheet, or a sheet is in two clusters."""
    ids = set(sheet_ids)
    out: dict[str, str] = {}
    for name, members in clusters.items():
        for sheet in members:
            if sheet not in ids:
                raise SplitError(f"cluster {name!r} names a sheet not in the corpus: {sheet}")
            if sheet in out:
                raise SplitError(f"{sheet} is in two clusters: {out[sheet]!r} and {name!r}")
            out[sheet] = name
    return {sheet: out.get(sheet, sheet) for sheet in sorted(ids)}


def assign_splits(
    sheet_sizes: Mapping[str, int],
    clusters: Mapping[str, list[str]],
    ratios: Mapping[str, float] = RATIOS,
    seed: int = SEED,
    n_strata: int = N_STRATA,
) -> dict[str, str]:
    """Each sheet's split. Whole clusters are assigned, never parts of one.

    Clusters are sorted by their mean sheet size and cut into `n_strata` strata of about equal sheet counts.
    Within a stratum the clusters are shuffled (seeded) and placed larger ones first. Each goes to a split
    drawn with probability proportional to the room left under that split's target share of the stratum, so
    a big cluster is as likely to land in test as in train, and the small ones that come last even out the
    counts.
    """
    membership = cluster_of(sheet_sizes, clusters)
    units: dict[str, list[str]] = {}
    for sheet, name in membership.items():
        units.setdefault(name, []).append(sheet)
    mean_size = {name: sum(sheet_sizes[s] for s in ms) / len(ms) for name, ms in units.items()}
    ordered = sorted(units, key=lambda name: (mean_size[name], name))

    total = len(membership)
    strata: list[list[str]] = [[] for _ in range(n_strata)]
    seen = 0
    for name in ordered:
        strata[min(n_strata - 1, seen * n_strata // total)].append(name)
        seen += len(units[name])

    rng = random.Random(seed)
    split_of: dict[str, str] = {}
    for stratum in strata:
        rng.shuffle(stratum)
        stratum.sort(key=lambda name: -len(units[name]))  # stable: equal sizes keep the shuffled order
        n_sheets = sum(len(units[name]) for name in stratum)
        filled = dict.fromkeys(ratios, 0)
        names = list(ratios)
        for name in stratum:
            room = [ratios[s] * n_sheets - filled[s] for s in names]
            if sum(max(r, 0.0) for r in room) > 0:
                split = rng.choices(names, weights=[max(r, 0.0) for r in room])[0]
            else:
                split = names[room.index(max(room))]
            filled[split] += len(units[name])
            for sheet in units[name]:
                split_of[sheet] = split
    return dict(sorted(split_of.items()))


def split_report(
    split_of: Mapping[str, str], membership: Mapping[str, str], seed: int = SEED
) -> dict[str, object]:
    counts = {s: sum(1 for v in split_of.values() if v == s) for s in SPLITS}
    return {
        "seed": seed,
        "ratios": RATIOS,
        "strata": N_STRATA,
        "stratified_by": "n_chars (corpus_sheets.jsonl)",
        "counts": counts,
        "clusters": len(set(membership.values())),
        "sheets": {s: {"split": split_of[s], "cluster": membership[s]} for s in sorted(split_of)},
    }


def leaks(split_of: Mapping[str, str], membership: Mapping[str, str]) -> list[str]:
    """Clusters whose sheets are in more than one split (empty when the split is clean)."""
    seen: dict[str, set[str]] = {}
    for sheet, split in split_of.items():
        seen.setdefault(membership[sheet], set()).add(split)
    return sorted(name for name, splits in seen.items() if len(splits) > 1)


_SAFE_NAME = re.compile(r"^[a-z0-9-]+$")


def check_cluster_names(clusters: Mapping[str, list[str]]) -> None:
    for name in clusters:
        if not _SAFE_NAME.match(name):
            raise SplitError(f"cluster names are lowercase ASCII words joined by '-': {name!r}")
