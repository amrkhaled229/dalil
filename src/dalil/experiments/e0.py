"""Experiment E0: the BM25 ladder (systems 1 and 2a–2d) on the benchmark queries of one split.

Every system searches the full corpus (train sheets act as distractors). Results go to `results/e0/`:
`run.json` (what ran: git commit, corpus manifest hash, split, systems), `metrics.json` (means overall and
per dialect, source, type and bucket, plus the dialect gap), `per_query.jsonl` and one TREC run per system.

The headline dialect gap is read at rung 2c: BM25 with the whole normaliser and no dialect knowledge.
"""

from __future__ import annotations

import hashlib
import json
import platform
import subprocess
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path

from dalil import __version__
from dalil.corpus.who import PARSER_VERSION
from dalil.eval.metrics import Qrels, Run, breakdown, dialect_gap, per_query, write_run
from dalil.retrieval.bm25 import LADDER, LexicalRetriever, LexicalSystem

HEADLINE_SYSTEM = "bm25-2c-typo"
DEPTH = 100


def _git_commit(cwd: Path) -> str | None:
    try:
        sha = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=cwd, capture_output=True, text=True, check=True
        ).stdout.strip()
        dirty = subprocess.run(
            ["git", "status", "--porcelain", "--untracked-files=no"], cwd=cwd, capture_output=True, text=True
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None
    return sha + ("-dirty" if dirty else "")


def run_systems(
    passages: Mapping[str, str],
    queries: Sequence[Mapping[str, object]],
    systems: Sequence[LexicalSystem] = LADDER,
    depth: int = DEPTH,
) -> dict[str, Run]:
    runs: dict[str, Run] = {}
    for system in systems:
        retriever = LexicalRetriever(system, passages)
        runs[system.name] = {str(q["query_id"]): retriever.search(str(q["query"]), depth) for q in queries}
    return runs


def evaluate(
    runs: Mapping[str, Run], qrels: Qrels, queries: Sequence[Mapping[str, object]]
) -> tuple[dict[str, object], list[dict[str, object]]]:
    """Means per system and breakdown, and one row per (system, query). Only judged queries count."""
    judged = [q for q in queries if str(q["query_id"]) in qrels]
    info = {str(q["query_id"]): q for q in judged}
    metrics: dict[str, object] = {}
    rows: list[dict[str, object]] = []
    for name, run in runs.items():
        scores = per_query({qid: qrels[qid] for qid in info}, run)
        by: dict[str, object] = {}
        for field in ("dialect", "source", "type", "bucket"):
            by[field] = breakdown(scores, {qid: str(info[qid].get(field, "")) for qid in scores})
        by_dialect = by["dialect"]
        assert isinstance(by_dialect, dict)
        if all(d in by_dialect for d in ("msa", "egy", "glf", "lev")):
            by["dialect_gap_ndcg@10"] = dialect_gap(by_dialect)
        metrics[name] = by
        for qid, row in scores.items():
            rows.append({"system": name, "query_id": qid, "dialect": info[qid].get("dialect"), **row})
    return metrics, rows


def write_results(
    out_dir: Path,
    runs: Mapping[str, Run],
    metrics: Mapping[str, object],
    rows: Sequence[Mapping[str, object]],
    *,
    split: str,
    n_queries: int,
    manifest: Path,
    repo: Path,
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, run in runs.items():
        write_run(out_dir / "runs" / f"{name}.trec", run, name, DEPTH)
    run_info = {
        "experiment": "e0",
        "created": datetime.now(UTC).isoformat(timespec="seconds"),
        "git_commit": _git_commit(repo),
        "dalil_version": __version__,
        "python": platform.python_version(),
        "parser_version": PARSER_VERSION,
        "corpus_manifest_sha256": hashlib.sha256(manifest.read_bytes()).hexdigest(),
        "split": split,
        "queries": n_queries,
        "depth": DEPTH,
        "headline_system": HEADLINE_SYSTEM,
        "systems": [
            {"name": s.name, "level": s.level.value, "typos": s.typos, "lexicon": s.lexicon} for s in LADDER
        ],
    }
    (out_dir / "run.json").write_text(json.dumps(run_info, indent=2) + "\n", encoding="utf-8")
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    with (out_dir / "per_query.jsonl").open("w", encoding="utf-8") as out:
        for row in rows:
            out.write(json.dumps(row, ensure_ascii=False) + "\n")


def summary_table(metrics: Mapping[str, object]) -> str:
    """A plain-text table: nDCG@10 per system, overall and per dialect, and the gap."""
    lines = [f"{'system':18} {'all':>6} {'msa':>6} {'egy':>6} {'glf':>6} {'lev':>6} {'gap':>6}"]
    for name, by in metrics.items():
        assert isinstance(by, dict)
        dialects = by["dialect"]
        cells = [dialects.get(d, {}).get("ndcg@10") for d in ("all", "msa", "egy", "glf", "lev")]
        cells.append(by.get("dialect_gap_ndcg@10"))
        text = " ".join(f"{c:6.3f}" if isinstance(c, float) else f"{'-':>6}" for c in cells)
        lines.append(f"{name:18} {text}")
    return "\n".join(lines)
