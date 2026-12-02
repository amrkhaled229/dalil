"""Command line: `dalil <command>`. Experiment commands arrive with their milestones."""

from __future__ import annotations

import argparse
from collections.abc import Sequence

from dalil.text import Level, tokens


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

    args = parser.parse_args(argv)
    if args.command == "normalise":
        levels = [Level(args.level)] if args.level else list(Level)
        for level in levels:
            print(f"{level.value:8} {' '.join(tokens(args.text, level))}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
