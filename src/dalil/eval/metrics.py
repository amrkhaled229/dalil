"""Retrieval metrics per query, their breakdowns, and the paired tests used to compare systems.

* nDCG@10 with graded labels (2 = the chunk that answers, 1 = another chunk of the same sheet) and linear
  gain, as in trec_eval and ranx's `ndcg`. The headline metric.
* MRR@10 of the answering chunk (grade 2).
* Recall@k at sheet level: the share of the right sheets that have any chunk in the top k chunks.

Runs and qrels read and write TREC files, so trec_eval or ranx can check any number here
(`tests/test_eval.py` cross-checks against ranx when it is installed).
"""

from __future__ import annotations

import math
import random
import statistics
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path

Qrels = dict[str, dict[str, int]]  # query → chunk → grade
Run = dict[str, dict[str, float]]  # query → chunk → score

NDCG_K = 10
MRR_K = 10
RECALL_KS = (5, 20)
ANSWER_GRADE = 2


def ranking(scores: Mapping[str, float], k: int | None = None) -> list[str]:
    """Documents by score, best first; ties broken by ID so every tool ranks them the same way."""
    ordered = sorted(scores, key=lambda doc: (-scores[doc], doc))
    return ordered if k is None else ordered[:k]


def ndcg(grades: Mapping[str, int], ranked: Sequence[str], k: int = NDCG_K) -> float:
    dcg = sum(grades.get(doc, 0) / math.log2(i + 2) for i, doc in enumerate(ranked[:k]))
    ideal = sorted((g for g in grades.values() if g > 0), reverse=True)[:k]
    idcg = sum(g / math.log2(i + 2) for i, g in enumerate(ideal))
    return dcg / idcg if idcg else 0.0


def reciprocal_rank(grades: Mapping[str, int], ranked: Sequence[str], k: int = MRR_K) -> float:
    for i, doc in enumerate(ranked[:k]):
        if grades.get(doc, 0) >= ANSWER_GRADE:
            return 1.0 / (i + 1)
    return 0.0


def sheet_of(chunk_id: str) -> str:
    """ "who:diabetes#s2c0" → "diabetes"."""
    return chunk_id.split(":", 1)[-1].split("#", 1)[0]


def sheet_recall(grades: Mapping[str, int], ranked: Sequence[str], k: int) -> float:
    wanted = {sheet_of(doc) for doc, g in grades.items() if g >= ANSWER_GRADE}
    if not wanted:
        return 0.0
    found = {sheet_of(doc) for doc in ranked[:k]}
    return len(wanted & found) / len(wanted)


def per_query(qrels: Qrels, run: Run) -> dict[str, dict[str, float]]:
    """Every metric for every query in the qrels. A query the run doesn't cover scores 0."""
    out: dict[str, dict[str, float]] = {}
    for qid in sorted(qrels):
        ranked = ranking(run.get(qid, {}))
        grades = qrels[qid]
        row = {f"ndcg@{NDCG_K}": ndcg(grades, ranked), f"mrr@{MRR_K}": reciprocal_rank(grades, ranked)}
        for k in RECALL_KS:
            row[f"recall@{k}"] = sheet_recall(grades, ranked, k)
        out[qid] = row
    return out


def mean_metrics(rows: Iterable[Mapping[str, float]]) -> dict[str, float]:
    rows = list(rows)
    if not rows:
        return {}
    return {name: statistics.fmean(row[name] for row in rows) for name in rows[0]}


def breakdown(
    scores: Mapping[str, Mapping[str, float]], group_of: Mapping[str, str]
) -> dict[str, dict[str, float]]:
    """Mean metrics overall and for each group (dialect, source, bucket ...), with the query count."""
    groups: dict[str, list[Mapping[str, float]]] = {"all": list(scores.values())}
    for qid, row in scores.items():
        groups.setdefault(group_of[qid], []).append(row)
    return {name: {**mean_metrics(rows), "n": len(rows)} for name, rows in sorted(groups.items())}


def dialect_gap(by_dialect: Mapping[str, Mapping[str, float]], metric: str = f"ndcg@{NDCG_K}") -> float:
    """MSA's score minus the mean over the three dialects: how much dialect costs a system."""
    dialects = [by_dialect[d][metric] for d in ("egy", "glf", "lev")]
    return by_dialect["msa"][metric] - statistics.fmean(dialects)


# --- paired comparisons ----------------------------------------------------------------------------------


def paired_randomization(a: Sequence[float], b: Sequence[float], n: int = 10_000, seed: int = 13) -> float:
    """Two-sided p-value that systems a and b score the same on average, by flipping the sign of each
    per-query difference at random (Fisher's randomization test, as in Smucker et al. 2007)."""
    if len(a) != len(b) or not a:
        raise ValueError("need the same, non-empty set of queries for both systems")
    diffs = [x - y for x, y in zip(a, b, strict=True)]
    observed = abs(sum(diffs))
    rng = random.Random(seed)
    hits = sum(
        1 for _ in range(n) if abs(sum(d if rng.random() < 0.5 else -d for d in diffs)) >= observed - 1e-12
    )
    return (hits + 1) / (n + 1)


def bootstrap_ci(
    a: Sequence[float], b: Sequence[float], n: int = 10_000, seed: int = 13, level: float = 0.95
) -> tuple[float, float, float]:
    """Mean of a − b with a paired-bootstrap confidence interval: (mean, low, high)."""
    diffs = [x - y for x, y in zip(a, b, strict=True)]
    rng = random.Random(seed)
    means = sorted(statistics.fmean(rng.choices(diffs, k=len(diffs))) for _ in range(n))
    tail = (1 - level) / 2
    return statistics.fmean(diffs), means[int(tail * n)], means[min(n - 1, int((1 - tail) * n))]


def holm(p_values: Mapping[str, float]) -> dict[str, float]:
    """Holm–Bonferroni adjusted p-values (for the per-dialect comparisons)."""
    order = sorted(p_values, key=p_values.__getitem__)
    adjusted: dict[str, float] = {}
    running = 0.0
    for i, name in enumerate(order):
        running = max(running, min(1.0, (len(order) - i) * p_values[name]))
        adjusted[name] = running
    return adjusted


# --- TREC files ------------------------------------------------------------------------------------------


def write_run(path: Path, run: Run, name: str, depth: int = 100) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as out:
        for qid in sorted(run):
            for rank, doc in enumerate(ranking(run[qid], depth), 1):
                out.write(f"{qid} Q0 {doc} {rank} {run[qid][doc]:.6f} {name}\n")


def read_run(path: Path) -> Run:
    run: Run = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        qid, _, doc, _, score, _ = line.split()
        run.setdefault(qid, {})[doc] = float(score)
    return run


def write_qrels(path: Path, qrels: Qrels) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as out:
        for qid in sorted(qrels):
            for doc in sorted(qrels[qid]):
                out.write(f"{qid} 0 {doc} {qrels[qid][doc]}\n")


def read_qrels(path: Path) -> Qrels:
    qrels: Qrels = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            qid, _, doc, grade = line.split()
            qrels.setdefault(qid, {})[doc] = int(grade)
    return qrels
