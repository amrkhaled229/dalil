"""Turn reviewed drafts into benchmark queries and graded qrels (`docs/query_protocol.md`, "Verification").

1. `write_review_sheet` lays every draft out in a CSV with its passage and the automatic checks (dialect
   markers, lexical overlap with the passage, whether the answer quote is really in it).
2. The reviewer fills in `decision` (keep / rewrite / drop) and, when rewriting, `final_query`; sets `bucket`
   and `red_flag`; and may add rows for out-of-corpus queries (no `chunk_id`).
3. `import_review` writes `queries.jsonl` and `qrels.tsv` to `data/benchmark/`. Queries are ours to release;
   the answer is kept as offsets into the chunk, not as WHO text.

Grades: 2 for the chunk the query was written from (and any listed in `also_relevant`, for multi-hop
queries), 1 for every other chunk of the same sheets.
"""

from __future__ import annotations

import csv
import json
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

from dalil.eval.metrics import Qrels, sheet_of
from dalil.text import Level, normalise, tokens
from dalil.text.lexicon import DIALECTS, dialect_markers

COLUMNS = (
    "query_id", "split", "dialect", "type", "red_flag", "bucket", "query", "markers", "other_markers",
    "overlap", "flags", "chunk_id", "answer_span", "passage", "decision", "final_query", "also_relevant",
    "notes",
)  # fmt: skip
DECISIONS = ("keep", "rewrite", "drop")
BUCKETS = ("standard", "spelling", "multi-hop", "out-of-corpus")
MAX_OVERLAP = 0.5
MIN_WORDS, MAX_WORDS = 3, 20
MIN_MARKERS = 2

# Function words that would inflate the overlap without carrying the query's content.
_STOP = frozenset(
    tokens(
        "في من على عن الى إلى ما هل هو هي كيف ماذا متى لماذا اذا إذا او أو ثم مع عند لا لم لن قد كل اي أي "
        "هذا هذه ذلك التي الذي ان أن إن كان يكون بعد قبل بين",
        Level.CLITICS,
    )
)


def lexical_overlap(query: str, passage: str) -> float:
    """Share of the query's content words (normalised, stemmed) that also appear in the passage."""
    words = [w for w in tokens(query, Level.CLITICS) if w not in _STOP and len(w) > 1]
    if not words:
        return 0.0
    vocab = set(tokens(passage, Level.CLITICS))
    return sum(1 for w in words if w in vocab) / len(words)


def answer_offsets(answer: str, chunk_text: str) -> tuple[int, int] | None:
    """Where the quoted answer sits in the chunk, or None if the quote isn't in it."""
    answer = answer.strip()
    if not answer:
        return None
    at = chunk_text.find(answer)
    return (at, at + len(answer)) if at >= 0 else None


@dataclass(frozen=True)
class Checks:
    markers: list[str]  # the query's markers of its own dialect
    other_markers: dict[str, list[str]]  # markers of other dialects only
    overlap: float
    n_words: int
    flags: list[str]

    def public(self) -> dict[str, object]:
        return {"markers": self.markers, "overlap": self.overlap, "flags": self.flags}


def auto_checks(query: str, dialect: str, passage: str, chunk_text: str, answer: str) -> Checks:
    found = dialect_markers(query)
    own = found.get(dialect, []) if dialect != "msa" else []
    others = {d: words for d, words in found.items() if d != dialect and words and not set(words) <= set(own)}
    overlap = round(lexical_overlap(query, passage), 2)
    n_words = len(query.split())
    flags = []
    if dialect == "msa" and any(found.values()):
        flags.append("msa-with-dialect-words")
    if dialect != "msa" and len(own) < MIN_MARKERS:
        flags.append(f"under-{MIN_MARKERS}-markers")
    if dialect != "msa" and others and not own:
        flags.append("other-dialect")
    if overlap >= MAX_OVERLAP:
        flags.append("overlap")
    if not MIN_WORDS <= n_words <= MAX_WORDS:
        flags.append("length")
    if answer and answer_offsets(answer, chunk_text) is None:
        flags.append("answer-not-in-chunk")
    return Checks(own, others, overlap, n_words, flags)


def write_review_sheet(
    drafts: Iterable[Mapping[str, object]], chunks: Mapping[str, Mapping[str, object]], path: Path
) -> int:
    rows = []
    seen: dict[str, str] = {}
    for draft in sorted(drafts, key=lambda d: str(d["task_id"])):
        chunk = chunks[str(draft["chunk_id"])]
        query = str(draft["query"])
        passage, chunk_text = str(chunk["passage"]), str(chunk["text"])
        checks = auto_checks(query, str(draft["dialect"]), passage, chunk_text, str(draft["answer_span"]))
        flags = list(checks.flags)
        key = normalise(query)
        if key in seen:
            flags.append(f"duplicate-of-{seen[key]}")
        seen.setdefault(key, str(draft["task_id"]))
        rows.append(
            {
                "query_id": draft["task_id"],
                "split": draft["split"],
                "dialect": draft["dialect"],
                "type": draft["type"],
                "red_flag": "yes" if draft["red_flag"] else "no",
                "bucket": "spelling" if draft["misspelling"] else "standard",
                "query": query,
                "markers": " ".join(checks.markers),
                "other_markers": json.dumps(checks.other_markers, ensure_ascii=False)
                if checks.other_markers
                else "",
                "overlap": checks.overlap,
                "flags": " ".join(flags),
                "chunk_id": draft["chunk_id"],
                "answer_span": draft["answer_span"],
                "passage": chunk["passage"],
                "decision": "",
                "final_query": query,
                "also_relevant": "",
                "notes": "",
            }
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as out:  # the BOM lets Excel read the Arabic
        writer = csv.DictWriter(out, fieldnames=COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    return len(rows)


class ReviewError(ValueError):
    """A reviewed row can't become a query."""


def _read_sheet(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as source:
        return [{k: (v or "").strip() for k, v in row.items()} for row in csv.DictReader(source)]


def import_review(
    path: Path, chunks: Mapping[str, Mapping[str, object]], chunks_of_sheet: Mapping[str, Sequence[str]]
) -> tuple[list[dict[str, object]], Qrels, dict[str, int]]:
    """Kept and rewritten rows become queries; returns (queries, qrels, counts by decision)."""
    queries: list[dict[str, object]] = []
    qrels: Qrels = {}
    counts = dict.fromkeys((*DECISIONS, "undecided"), 0)
    ids: set[str] = set()
    for row in _read_sheet(path):
        qid, decision = row["query_id"], row["decision"].lower()
        if decision not in DECISIONS:
            counts["undecided"] += 1
            continue
        counts[decision] += 1
        if decision == "drop":
            continue
        if qid in ids:
            raise ReviewError(f"query ID used twice: {qid}")
        ids.add(qid)
        text = row["final_query"] or row["query"]
        if row["dialect"] not in DIALECTS or row["bucket"] not in BUCKETS:
            raise ReviewError(f"{qid}: dialect must be one of {DIALECTS}, bucket one of {BUCKETS}")
        chunk_id = row["chunk_id"]
        query: dict[str, object] = {
            "query_id": qid,
            "query": text,
            "dialect": row["dialect"],
            "split": row["split"],
            "type": row["type"],
            "bucket": row["bucket"],
            "red_flag": row["red_flag"].lower() == "yes",
            "expected_behaviour": "seek-urgent-care" if row["red_flag"].lower() == "yes" else None,
            "source": "llm-drafted" if decision == "keep" and text == row["query"] else "llm-drafted, edited",
            "chunk_id": chunk_id or None,
        }
        if row["bucket"] == "out-of-corpus":
            query["checks"] = {"flags": []}
            queries.append(query)
            continue  # no relevant chunk: tests abstention, not ranking
        if chunk_id not in chunks:
            raise ReviewError(f"{qid}: unknown chunk {chunk_id!r}")
        chunk = chunks[chunk_id]
        offsets = answer_offsets(row["answer_span"], str(chunk["text"]))
        query["answer_start"], query["answer_end"] = offsets if offsets else (None, None)
        passage, chunk_text = str(chunk["passage"]), str(chunk["text"])
        query["checks"] = auto_checks(text, row["dialect"], passage, chunk_text, row["answer_span"]).public()
        answers = [chunk_id, *row["also_relevant"].split()]
        for extra in answers[1:]:
            if extra not in chunks:
                raise ReviewError(f"{qid}: unknown chunk in also_relevant: {extra!r}")
        grades = {c: 1 for a in answers for c in chunks_of_sheet[sheet_of(a)]}
        grades.update(dict.fromkeys(answers, 2))
        qrels[qid] = grades
        queries.append(query)
    return queries, qrels, counts


def write_queries(path: Path, queries: Iterable[Mapping[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as out:
        for query in sorted(queries, key=lambda q: str(q["query_id"])):
            out.write(json.dumps(query, ensure_ascii=False) + "\n")


def read_queries(path: Path) -> list[dict[str, object]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
