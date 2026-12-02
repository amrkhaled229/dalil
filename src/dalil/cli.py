"""Command line: `dalil <command>`. Experiment commands arrive with their milestones."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from collections.abc import Sequence
from pathlib import Path

from dalil.config import get_settings
from dalil.text import Level, tokens


def _normalise(args: argparse.Namespace) -> int:
    levels = [Level(args.level)] if args.level else list(Level)
    for level in levels:
        print(f"{level.value:8} {' '.join(tokens(args.text, level))}")
    return 0


def _corpus(args: argparse.Namespace) -> int:
    from dalil.corpus.build import (
        CorpusPaths,
        build_corpus,
        corpus_stats,
        fetch_corpus,
        verify,
        write_outputs,
    )
    from dalil.corpus.fetch import PoliteFetcher, RawCache, make_client

    settings = get_settings()
    paths = CorpusPaths(settings.data_dir)
    cache = RawCache(paths.raw)

    if args.action == "fetch":
        with make_client(settings.fetch_contact) as client:
            fetcher = PoliteFetcher(client, delay=args.delay)
            report = fetch_corpus(fetcher, cache, limit=args.limit, refresh_listing=args.refresh_listing)
        print(
            f"listed {report.listed}, already cached {report.cached}, "
            f"fetched {report.fetched}, failed {len(report.failures)}"
        )
        return 1 if report.failures else 0

    if args.action == "build":
        sheets, chunks, parse_failures = build_corpus(cache, args.max_words)
        stats = corpus_stats(sheets, chunks, cache, args.max_words, parse_failures)
        write_outputs(paths, sheets, chunks, stats)
        words = stats["words_per_chunk"]
        print(
            f"{len(sheets)} sheets, {stats['sections']} sections, {len(chunks)} chunks "
            f"(words per chunk: median {words.get('median')}, max {words.get('max')})"
        )
        if parse_failures:
            print(f"skipped {len(parse_failures)} pages the parser could not read: {parse_failures}")
        if stats["low_coverage_sheets"]:
            print(f"low text coverage, check the parser: {stats['low_coverage_sheets']}")
        print(f"wrote {paths.manifest} and {paths.meta}")
        return 0

    problems = verify(paths, cache)
    for problem in problems[:50]:
        print(problem)
    print("manifest matches the rebuild" if not problems else f"{len(problems)} differences")
    return 1 if problems else 0


def _splits(args: argparse.Namespace) -> int:
    from dalil.corpus.build import CorpusPaths
    from dalil.data.splits import (
        assign_splits,
        check_cluster_names,
        cluster_of,
        leaks,
        load_clusters,
        propose_clusters,
        split_report,
    )

    paths = CorpusPaths(get_settings().data_dir)
    if args.action == "propose":
        sheets = [json.loads(line) for line in paths.sheets_text.read_text(encoding="utf-8").splitlines()]
        titles = {row["sheet_id"]: row["title"] for row in sheets}
        for group in propose_clusters(titles):
            print(f"{len(group):2}  " + "  ".join(f"{s} ({titles[s]})" for s in group))
        return 0

    rows = [json.loads(line) for line in paths.sheets_public.read_text(encoding="utf-8").splitlines()]
    sizes = {row["sheet_id"]: int(row["n_chars"]) for row in rows}
    clusters = load_clusters(paths.clusters)
    check_cluster_names(clusters)
    membership = cluster_of(sizes, clusters)
    split_of = assign_splits(sizes, clusters)
    if leaked := leaks(split_of, membership):
        print(f"clusters split across splits: {leaked}")
        return 1
    report = split_report(split_of, membership)
    paths.splits.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    counts = report["counts"]
    print(f"{len(split_of)} sheets in {report['clusters']} clusters: {counts}; wrote {paths.splits}")
    return 0


def _load_jsonl(path: Path) -> list[dict[str, object]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _need(path: Path, hint: str) -> bool:
    if path.exists():
        return True
    print(f"{path} is missing: {hint}")
    return False


def _queries(args: argparse.Namespace) -> int:
    from dalil.bench import draft, review
    from dalil.corpus.build import CorpusPaths

    settings = get_settings()
    paths = CorpusPaths(settings.data_dir)
    if not _need(paths.chunks_text, "run `dalil corpus build` first"):
        return 1
    chunks = {str(c["chunk_id"]): c for c in _load_jsonl(paths.chunks_text)}

    if args.action == "plan":
        split_of = {s: str(v["split"]) for s, v in json.loads(paths.splits.read_text())["sheets"].items()}
        tasks = draft.plan_tasks(list(chunks.values()), split_of)
        draft.write_tasks(paths.draft_tasks, tasks)
        n_chunks = len({t.chunk_id for t in tasks})
        print(f"{len(tasks)} drafting tasks over {n_chunks} chunks; wrote {paths.draft_tasks}")
        return 0

    if args.action == "draft":
        if not _need(paths.draft_tasks, "run `dalil queries plan` first"):
            return 1
        tasks = draft.read_tasks(paths.draft_tasks)
        if args.dry_run:
            for task in tasks[: args.limit or 1]:
                print(f"--- {task.task_id}\n{draft.build_prompt(task, chunks[task.chunk_id])}")
            return 0
        if settings.gemini_api_key is None:
            print("GEMINI_API_KEY is not set: add it to .env (see .env.example), then run this again.")
            return 1
        import httpx

        with httpx.Client() as http:
            client = draft.GeminiClient(
                settings.gemini_api_key.get_secret_value(),
                http,
                model=args.model or draft.MODEL,
                delay=args.delay,
            )
            try:
                done, failed = draft.draft_queries(tasks, chunks, client, paths.drafts, args.limit)
            except draft.QuotaExhausted as error:
                print(f"stopped: {error}; it resets at midnight Pacific. The drafts so far are saved.")
                return 2
        print(f"drafted {done}, failed {failed}; drafts in {paths.drafts} (rerun to retry the failures)")
        return 1 if failed else 0

    if args.action == "review-sheet":
        if not _need(paths.drafts, "run `dalil queries draft` first"):
            return 1
        n = review.write_review_sheet(_load_jsonl(paths.drafts), chunks, paths.review_sheet)
        print(f"{n} drafts to review in {paths.review_sheet} (see docs/query_protocol.md, Verification)")
        return 0

    if not _need(paths.review_sheet, "run `dalil queries review-sheet` and fill it in first"):
        return 1
    chunks_of_sheet: dict[str, list[str]] = {}
    for chunk_id, chunk in chunks.items():
        chunks_of_sheet.setdefault(str(chunk["sheet_id"]), []).append(chunk_id)
    queries, qrels, counts = review.import_review(paths.review_sheet, chunks, chunks_of_sheet)
    review.write_queries(paths.queries, queries)
    from dalil.eval.metrics import write_qrels

    write_qrels(paths.qrels, qrels)
    print(f"{counts}; wrote {len(queries)} queries to {paths.queries} and qrels to {paths.qrels}")
    return 0


def _run(args: argparse.Namespace) -> int:
    from dalil.bench.review import read_queries
    from dalil.corpus.build import CorpusPaths
    from dalil.eval.metrics import read_qrels
    from dalil.experiments import e0

    settings = get_settings()
    paths = CorpusPaths(settings.data_dir)
    queries_path = Path(args.queries) if args.queries else paths.queries
    qrels_path = Path(args.qrels) if args.qrels else paths.qrels
    hint = "draft and review queries first (docs/query_protocol.md)"
    if not (_need(paths.chunks_text, "run `dalil corpus build` first") and _need(queries_path, hint)):
        return 1
    passages = {str(c["chunk_id"]): str(c["passage"]) for c in _load_jsonl(paths.chunks_text)}
    queries = [q for q in read_queries(queries_path) if args.split == "all" or q["split"] == args.split]
    qrels = read_qrels(qrels_path)
    runs = e0.run_systems(passages, queries)
    metrics, rows = e0.evaluate(runs, qrels, queries)
    out_dir = Path(args.out) if args.out else settings.results_dir / f"e0-{args.split}"
    e0.write_results(
        out_dir, runs, metrics, rows, split=args.split, n_queries=len(queries), manifest=paths.manifest,
        repo=Path.cwd(),
    )  # fmt: skip
    print(e0.summary_table(metrics))
    print(f"wrote {out_dir}")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="dalil", description="Dialect-robust Arabic health search.")
    commands = parser.add_subparsers(dest="command", required=True)

    show = commands.add_parser("normalise", help="Show a text's search tokens at each normalisation level.")
    show.add_argument("text")
    show.add_argument(
        "--level",
        choices=[level.value for level in Level],
        help="Show only this level (default: all levels).",
    )
    show.set_defaults(handler=_normalise)

    corpus = commands.add_parser("corpus", help="Fetch, build or verify the WHO Arabic fact-sheet corpus.")
    actions = corpus.add_subparsers(dest="action", required=True)
    fetch = actions.add_parser("fetch", help="Politely fetch the fact sheets not yet cached.")
    fetch.add_argument("--delay", type=float, default=5.0, help="Seconds between requests (default 5).")
    fetch.add_argument("--limit", type=int, help="Fetch at most this many new pages.")
    fetch.add_argument("--refresh-listing", action="store_true", help="Re-fetch the listing page.")
    build = actions.add_parser("build", help="Parse and chunk the cached pages; write the manifest.")
    build.add_argument("--max-words", type=int, default=180, help="Maximum words per chunk (default 180).")
    actions.add_parser("verify", help="Rebuild from the cache and compare with the released manifest.")
    corpus.set_defaults(handler=_corpus)

    splits = commands.add_parser("splits", help="Cluster related sheets and split them into train/dev/test.")
    split_actions = splits.add_subparsers(dest="action", required=True)
    split_actions.add_parser("propose", help="Print candidate clusters of related sheets, for review.")
    split_actions.add_parser("make", help="Split the reviewed clusters (seed 13); write splits.json.")
    splits.set_defaults(handler=_splits)

    queries = commands.add_parser("queries", help="Draft, review and import the benchmark queries.")
    query_actions = queries.add_subparsers(dest="action", required=True)
    query_actions.add_parser("plan", help="Sample the chunks and dialects to draft from (seed 13).")
    draft = query_actions.add_parser("draft", help="Draft queries with Gemini (needs GEMINI_API_KEY).")
    draft.add_argument("--limit", type=int, help="Draft at most this many tasks (or print as many prompts).")
    draft.add_argument("--delay", type=float, default=6.0, help="Seconds between Gemini calls (default 6).")
    draft.add_argument("--dry-run", action="store_true", help="Print the prompts instead of calling Gemini.")
    draft.add_argument("--model", default=None, help="Gemini model (default: the protocol's).")
    query_actions.add_parser("review-sheet", help="Write the drafts and their checks to a CSV for review.")
    query_actions.add_parser("import-review", help="Turn the reviewed CSV into queries.jsonl and qrels.tsv.")
    queries.set_defaults(handler=_queries)

    run = commands.add_parser("run", help="Run an experiment.")
    run.add_argument("experiment", choices=["e0"], help="e0: the BM25 ladder.")
    run.add_argument("--split", choices=["dev", "test", "all"], default="test")
    run.add_argument("--queries", help="Queries file (default: data/benchmark/queries.jsonl).")
    run.add_argument("--qrels", help="Qrels file (default: data/benchmark/qrels.tsv).")
    run.add_argument("--out", help="Output directory (default: results/e0-<split>).")
    run.set_defaults(handler=_run)

    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s", stream=sys.stderr)
    return int(args.handler(args))


if __name__ == "__main__":
    raise SystemExit(main())
