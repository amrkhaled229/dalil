# Dalil (دليل)

Ask about a health topic in your own Arabic dialect and get a cited answer drawn from WHO's Arabic fact sheets. A public benchmark measures how much dialect hurts Arabic health-information retrieval, and how much each fix recovers: normalisation, multilingual embedders, and a fine-tuned embedding model.

> **Status:** Milestone M1, corpus. The Arabic normaliser and the WHO corpus pipeline are done; the benchmark queries and models come next.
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
| `src/dalil/corpus/` | Polite fetcher (robots.txt, 5 s between requests, local cache), WHO fact-sheet parser and section-aware chunker. |
| `data/benchmark/` | Released corpus files: chunk IDs, URLs, offsets, hashes and statistics. No WHO text. |
| `src/dalil/config.py` | Settings read from environment variables or `.env` (see `.env.example`). |
| `scripts/make_normaliser_fixtures.mjs` | Regenerates the golden fixtures by running the TypeScript originals under Node. |

## Corpus

The corpus is WHO's Arabic fact sheets (https://www.who.int/ar/news-room/fact-sheets). WHO's web pages are "all rights reserved", so this repo does **not** contain their text. It releases, for every passage, the sheet URL, character offsets into a canonical text and a SHA-256 hash. Anyone can rebuild the identical passages from WHO's site and check them:

```bash
uv run dalil corpus fetch    # politely fetch the fact sheets into data/raw/ (gitignored)
uv run dalil corpus build    # parse and chunk; writes data/interim/ (gitignored) and the manifest
uv run dalil corpus verify   # rebuild from the cache and compare with data/benchmark/corpus_manifest.jsonl
```

The fetcher identifies itself as `DalilResearchFetcher`, obeys robots.txt and waits 5 s between requests. Set `DALIL_FETCH_CONTACT` in `.env` to add a contact address to its User-Agent. `verify` reports any passage whose text has changed since the manifest was built, because WHO updates its fact sheets.

A sheet's canonical text is its article body: section headings, paragraphs, list items (`- `) and table rows (cells joined by ` | `). Reference lists, citation lines in Latin script, short link-only "see also" lines and `---` separators are left out. Passages are packed from whole lines up to 180 words and never cross a section.

| File | Contents |
|---|---|
| `data/benchmark/corpus_manifest.jsonl` | One row per passage: `chunk_id`, `sheet_id`, `url`, section and chunk index, `start`/`end` offsets, word count, `sha256` |
| `data/benchmark/corpus_sheets.jsonl` | One row per sheet: URL (Arabic and English), year, size, section and chunk counts, hash of its canonical text |
| `data/benchmark/corpus_meta.json` | Parser version, chunk size, fetch dates and corpus statistics |

## Results

Results tables are generated from `results/` and will appear here from Milestone M3.

## Licence

To be confirmed before the first public release.
