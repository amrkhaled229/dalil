# Dalil (دليل)

Ask about a health topic in your own Arabic dialect and get a cited answer drawn from WHO's Arabic fact sheets. A public benchmark measures how much dialect hurts Arabic health-information retrieval, and how much each fix recovers: normalisation, multilingual embedders, and a fine-tuned embedding model.

> **Status:** Milestone M0, foundations. The repo skeleton and the Arabic normaliser are done; the corpus, benchmark and models come next.
>
> **Not medical advice.** Dalil points to public-health information and its sources. It does not diagnose or treat.

## Quickstart

```bash
uv sync
uv run pytest
uv run dalil normalise "بطني بتوجعني من امبارح"
```

`make help` lists the other commands (lint, format, golden fixtures).

## What's here

| Path | What it is |
|---|---|
| `src/dalil/text/normalise.py` | Arabic search normalisation: orthographic folding, clitic and article stripping, one-typo matching. A character-for-character port of the TypeScript originals, checked against golden outputs from them. |
| `src/dalil/config.py` | Settings read from environment variables or `.env` (see `.env.example`). |
| `scripts/make_normaliser_fixtures.mjs` | Regenerates the golden fixtures by running the TypeScript originals under Node. |

## Results

Results tables are generated from `results/` and will appear here from Milestone M3.

## Licence

To be confirmed before the first public release.
