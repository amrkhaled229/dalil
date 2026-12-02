"""Fetch, build and verify the WHO Arabic corpus.

Outputs, under the data directory:

* `raw/who/ar/`: cached pages and their fetch metadata (gitignored: WHO text is not ours to publish);
* `interim/who_ar_sheets.jsonl`, `interim/who_ar_chunks.jsonl`: canonical text and passages (gitignored);
* `benchmark/corpus_manifest.jsonl`, `benchmark/corpus_sheets.jsonl`, `benchmark/corpus_meta.json`: IDs,
  URLs, offsets, hashes and statistics, with no WHO text. These are released, and `verify` checks a rebuild
  against them.
"""

from __future__ import annotations

import json
import logging
import statistics
from collections.abc import Iterable
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path

from dalil.corpus.chunk import DEFAULT_MAX_WORDS, Chunk, chunk_sheet
from dalil.corpus.fetch import FetchError, PoliteFetcher, RawCache, RobotsDisallowed
from dalil.corpus.who import LISTING_URL, PARSER_VERSION, Sheet, discover, parse, sheet_id_from_url

log = logging.getLogger(__name__)

LISTING_KEY = "_listing"
FAILURES_FILE = "_failures.json"
LOW_COVERAGE = 0.9


@dataclass(frozen=True)
class CorpusPaths:
    data_dir: Path

    @property
    def raw(self) -> Path:
        return self.data_dir / "raw" / "who" / "ar"

    @property
    def interim(self) -> Path:
        return self.data_dir / "interim"

    @property
    def benchmark(self) -> Path:
        return self.data_dir / "benchmark"

    @property
    def manifest(self) -> Path:
        return self.benchmark / "corpus_manifest.jsonl"

    @property
    def sheets_public(self) -> Path:
        return self.benchmark / "corpus_sheets.jsonl"

    @property
    def meta(self) -> Path:
        return self.benchmark / "corpus_meta.json"

    @property
    def clusters(self) -> Path:
        return self.benchmark / "sheet_clusters.json"

    @property
    def splits(self) -> Path:
        return self.benchmark / "splits.json"

    @property
    def draft_tasks(self) -> Path:
        return self.benchmark / "draft_tasks.jsonl"

    @property
    def queries(self) -> Path:
        return self.benchmark / "queries.jsonl"

    @property
    def qrels(self) -> Path:
        return self.benchmark / "qrels.tsv"

    @property
    def drafts(self) -> Path:
        return self.interim / "query_drafts.jsonl"

    @property
    def review_sheet(self) -> Path:
        return self.interim / "query_review.csv"

    @property
    def sheets_text(self) -> Path:
        return self.interim / "who_ar_sheets.jsonl"

    @property
    def chunks_text(self) -> Path:
        return self.interim / "who_ar_chunks.jsonl"


@dataclass
class FetchReport:
    listed: int = 0
    fetched: int = 0
    cached: int = 0
    failures: dict[str, str] = field(default_factory=dict)


def fetch_corpus(
    fetcher: PoliteFetcher, cache: RawCache, *, limit: int | None = None, refresh_listing: bool = False
) -> FetchReport:
    """Fetch the listing page, then every fact sheet not already cached. Failures are recorded, not fatal."""
    if refresh_listing or not cache.has(LISTING_KEY):
        cache.write(LISTING_KEY, *fetcher.get(LISTING_URL))
    listing_html, _ = cache.read(LISTING_KEY)
    urls = discover(listing_html)
    report = FetchReport(listed=len(urls))
    todo = [url for url in urls if not cache.has(str(sheet_id_from_url(url)))]
    report.cached = len(urls) - len(todo)
    if limit is not None:
        todo = todo[:limit]
    log.info("%d sheets listed, %d cached, fetching %d", report.listed, report.cached, len(todo))
    for i, url in enumerate(todo, 1):
        try:
            html, meta = fetcher.get(url)
        except (FetchError, RobotsDisallowed) as error:
            report.failures[url] = f"{type(error).__name__}: {error}"
            log.warning("failed %s: %s", url, error)
            continue
        cache.write(str(sheet_id_from_url(url)), html, meta)
        report.fetched += 1
        if i % 10 == 0 or i == len(todo):
            log.info("fetched %d/%d", i, len(todo))
    cache.root.mkdir(parents=True, exist_ok=True)
    (cache.root / FAILURES_FILE).write_text(json.dumps(report.failures, indent=2), encoding="utf-8")
    return report


def build_corpus(
    cache: RawCache, max_words: int = DEFAULT_MAX_WORDS
) -> tuple[list[Sheet], list[Chunk], dict[str, str]]:
    """Parse every cached sheet and chunk it, in sheet-ID order, so a rebuild is byte-for-byte the same.

    A page the parser can't read (a removed sheet with no article body, say) is skipped, not fatal: it is
    returned in the third value, sheet ID → reason.
    """
    sheets: list[Sheet] = []
    parse_failures: dict[str, str] = {}
    for key in cache.entries():
        if key.startswith("_"):
            continue
        html, meta = cache.read(key)
        try:
            sheets.append(parse(html, meta.url))
        except ValueError as error:
            parse_failures[key] = str(error)
            log.warning("skipped %s: %s", key, error)
    chunks = [chunk for sheet in sheets for chunk in chunk_sheet(sheet, max_words)]
    return sheets, chunks, parse_failures


def _write_jsonl(path: Path, rows: Iterable[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as out:
        for row in rows:
            out.write(json.dumps(row, ensure_ascii=False) + "\n")


def _read_jsonl(path: Path) -> list[dict[str, object]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def manifest_row(chunk: Chunk, url: str) -> dict[str, object]:
    return {
        "chunk_id": chunk.chunk_id,
        "sheet_id": chunk.sheet_id,
        "url": url,
        "section_index": chunk.section_index,
        "chunk_index": chunk.chunk_index,
        "start": chunk.start,
        "end": chunk.end,
        "n_words": chunk.n_words,
        "sha256": chunk.sha256,
    }


def _summary(values: list[int]) -> dict[str, float]:
    if not values:
        return {}
    deciles = statistics.quantiles(values, n=10) if len(values) > 1 else [values[0]] * 9
    return {
        "min": min(values),
        "p10": round(deciles[0], 1),
        "median": statistics.median(values),
        "p90": round(deciles[-1], 1),
        "max": max(values),
        "total": sum(values),
    }


def corpus_stats(
    sheets: list[Sheet],
    chunks: list[Chunk],
    cache: RawCache,
    max_words: int,
    parse_failures: dict[str, str] | None = None,
) -> dict[str, object]:
    fetched = [cache.read(s.sheet_id)[1].fetched_at for s in sheets]
    failures_path = cache.root / FAILURES_FILE
    failures = json.loads(failures_path.read_text(encoding="utf-8")) if failures_path.exists() else {}
    listing_urls = discover(cache.read(LISTING_KEY)[0]) if cache.has(LISTING_KEY) else []
    per_sheet = {s.sheet_id: 0 for s in sheets}
    for chunk in chunks:
        per_sheet[chunk.sheet_id] += 1
    years = [s.year for s in sheets if s.year]
    return {
        "source": "WHO Arabic fact sheets",
        "listing_url": LISTING_URL,
        "parser_version": PARSER_VERSION,
        "max_words": max_words,
        "built": datetime.now(UTC).date().isoformat(),
        "fetched_from": min(fetched) if fetched else None,
        "fetched_to": max(fetched) if fetched else None,
        "sheets_listed": len(listing_urls),
        "sheets_built": len(sheets),
        "fetch_failures": failures,
        "parse_failures": dict(sorted((parse_failures or {}).items())),
        "sections": sum(len(s.sections) for s in sheets),
        "chunks": len(chunks),
        "words_per_chunk": _summary([c.n_words for c in chunks]),
        "chunks_per_sheet": _summary(list(per_sheet.values())),
        "words_per_sheet": _summary([len(s.text.split()) for s in sheets]),
        "published_years": _summary(years),
        "low_coverage_sheets": {
            s.sheet_id: round(s.coverage, 3) for s in sheets if s.coverage < LOW_COVERAGE
        },
    }


def write_outputs(
    paths: CorpusPaths, sheets: list[Sheet], chunks: list[Chunk], stats: dict[str, object]
) -> None:
    urls = {s.sheet_id: s.url for s in sheets}
    per_sheet = {s.sheet_id: 0 for s in sheets}
    for chunk in chunks:
        per_sheet[chunk.sheet_id] += 1

    _write_jsonl(
        paths.sheets_text,
        (
            {
                "sheet_id": s.sheet_id,
                "url": s.url,
                "title": s.title,
                "published": s.published,
                "text": s.text,
                "sections": [
                    {"index": sec.index, "heading": sec.heading, "start": sec.start, "end": sec.end}
                    for sec in s.sections
                ],
                "coverage": round(s.coverage, 4),
            }
            for s in sheets
        ),
    )
    _write_jsonl(paths.chunks_text, ({**asdict(c), "passage": c.passage} for c in chunks))
    _write_jsonl(paths.manifest, (manifest_row(c, urls[c.sheet_id]) for c in chunks))
    _write_jsonl(
        paths.sheets_public,
        (
            {
                "sheet_id": s.sheet_id,
                "url": s.url,
                "url_en": s.url_en,
                "published_year": s.year,
                "n_chars": len(s.text),
                "n_sections": len(s.sections),
                "n_chunks": per_sheet[s.sheet_id],
                "text_sha256": s.text_sha256,
            }
            for s in sheets
        ),
    )
    paths.meta.parent.mkdir(parents=True, exist_ok=True)
    paths.meta.write_text(json.dumps(stats, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def verify(paths: CorpusPaths, cache: RawCache) -> list[str]:
    """Rebuild from the cached pages and list every way the result differs from the released manifest."""
    meta = json.loads(paths.meta.read_text(encoding="utf-8"))
    problems = []
    if meta["parser_version"] != PARSER_VERSION:
        problems.append(f"manifest built with parser v{meta['parser_version']}, this is v{PARSER_VERSION}")
    _, chunks, _ = build_corpus(cache, int(meta["max_words"]))
    rebuilt = {c.chunk_id: c for c in chunks}
    expected = {str(row["chunk_id"]): row for row in _read_jsonl(paths.manifest)}
    for chunk_id in sorted(expected.keys() - rebuilt.keys()):
        problems.append(f"missing: {chunk_id}")
    for chunk_id in sorted(rebuilt.keys() - expected.keys()):
        problems.append(f"unexpected: {chunk_id}")
    for chunk_id in sorted(expected.keys() & rebuilt.keys()):
        row, chunk = expected[chunk_id], rebuilt[chunk_id]
        if (row["start"], row["end"], row["sha256"]) != (chunk.start, chunk.end, chunk.sha256):
            problems.append(f"changed: {chunk_id}")
    return problems
