"""Command line: `dalil <command>`. Experiment commands arrive with their milestones."""

from __future__ import annotations

import argparse
import logging
import sys
from collections.abc import Sequence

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

    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s", stream=sys.stderr)
    return int(args.handler(args))


if __name__ == "__main__":
    raise SystemExit(main())
