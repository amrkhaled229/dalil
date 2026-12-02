from __future__ import annotations

import math
from pathlib import Path

import pytest

from dalil.eval.metrics import (
    bootstrap_ci,
    breakdown,
    dialect_gap,
    holm,
    paired_randomization,
    per_query,
    ranking,
    read_qrels,
    read_run,
    sheet_of,
    write_qrels,
    write_run,
)

QRELS = {
    "q1": {"who:a#s0c0": 2, "who:a#s0c1": 1},
    "q2": {"who:b#s1c0": 2},
}
RUN = {
    "q1": {"who:a#s0c1": 3.0, "who:x#s0c0": 2.0, "who:a#s0c0": 1.0},
    "q2": {"who:c#s0c0": 1.0},
}


def test_metrics_on_a_toy_run() -> None:
    scores = per_query(QRELS, RUN)
    # q1 ranks: a#s0c1 (grade 1), x (0), a#s0c0 (grade 2).
    dcg = 1 / math.log2(2) + 2 / math.log2(4)
    idcg = 2 / math.log2(2) + 1 / math.log2(3)
    assert scores["q1"]["ndcg@10"] == pytest.approx(dcg / idcg)
    assert scores["q1"]["mrr@10"] == pytest.approx(1 / 3)  # the answering chunk is third
    assert scores["q1"]["recall@5"] == 1.0  # some chunk of sheet "a" is in the top 5
    assert scores["q2"] == {"ndcg@10": 0.0, "mrr@10": 0.0, "recall@5": 0.0, "recall@20": 0.0}


def test_a_query_missing_from_the_run_scores_zero() -> None:
    assert per_query(QRELS, {"q1": RUN["q1"]})["q2"]["ndcg@10"] == 0.0


def test_ties_break_by_id_and_cutoffs_apply() -> None:
    assert ranking({"b": 1.0, "a": 1.0, "c": 2.0}) == ["c", "a", "b"]
    deep = {f"who:x#s0c{i}": 100.0 - i for i in range(20)} | {"who:b#s1c0": 1.0}
    assert per_query(QRELS, {"q2": deep})["q2"] == {
        "ndcg@10": 0.0,
        "mrr@10": 0.0,
        "recall@5": 0.0,
        "recall@20": 0.0,
    }
    assert sheet_of("who:influenza-seasonal#s3c1") == "influenza-seasonal"


def test_breakdown_and_dialect_gap() -> None:
    scores = {"m": {"ndcg@10": 0.9}, "e": {"ndcg@10": 0.5}, "g": {"ndcg@10": 0.6}, "l": {"ndcg@10": 0.7}}
    by = breakdown(scores, {"m": "msa", "e": "egy", "g": "glf", "l": "lev"})
    assert by["all"]["n"] == 4 and by["all"]["ndcg@10"] == pytest.approx(0.675)
    assert dialect_gap(by) == pytest.approx(0.9 - 0.6)


def test_paired_tests() -> None:
    same = [0.5, 0.2, 0.9, 0.4]
    assert paired_randomization(same, same, n=500) == 1.0
    assert paired_randomization([1.0] * 30, [0.0] * 30, n=2000) < 0.01
    mean, low, high = bootstrap_ci([1.0, 0.8, 0.9, 0.7], [0.5, 0.6, 0.4, 0.5], n=2000)
    assert mean == pytest.approx(0.35) and low <= mean <= high and low > 0
    assert holm({"x": 0.01, "y": 0.04, "z": 0.03}) == pytest.approx({"x": 0.03, "z": 0.06, "y": 0.06})
    with pytest.raises(ValueError):
        paired_randomization([1.0], [1.0, 2.0])


def test_trec_files_round_trip(tmp_path: Path) -> None:
    write_run(tmp_path / "run.trec", RUN, "toy")
    write_qrels(tmp_path / "qrels.tsv", QRELS)
    assert read_run(tmp_path / "run.trec") == RUN
    assert read_qrels(tmp_path / "qrels.tsv") == QRELS
    first = (tmp_path / "run.trec").read_text().splitlines()[0]
    assert first == "q1 Q0 who:a#s0c1 1 3.000000 toy"


def test_matches_ranx_when_installed() -> None:
    ranx = pytest.importorskip("ranx")
    ours = per_query(QRELS, RUN)
    theirs = ranx.evaluate(ranx.Qrels(QRELS), ranx.Run(RUN), ["ndcg@10", "mrr@10-l2"], return_mean=False)
    assert list(theirs["ndcg@10"]) == pytest.approx([ours[q]["ndcg@10"] for q in sorted(QRELS)])
    assert list(theirs["mrr@10-l2"]) == pytest.approx([ours[q]["mrr@10"] for q in sorted(QRELS)])
