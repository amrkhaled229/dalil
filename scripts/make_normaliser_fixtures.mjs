// Regenerates tests/fixtures/normaliser_golden.json by running the TypeScript originals under Node.
//
// The Python port in src/dalil/text/normalise.py must match these outputs exactly; the parity tests read
// this file. Run it with `make fixtures` (needs Node 23.6+, which runs .ts files by stripping types).
//
// Usage: node scripts/make_normaliser_fixtures.mjs <ForgeIt3D checkout> <inputs.json> <golden.json>

import { execFileSync } from 'node:child_process'
import { mkdtemp, readFile, rm, writeFile } from 'node:fs/promises'
import { tmpdir } from 'node:os'
import { basename, join, resolve } from 'node:path'
import { pathToFileURL } from 'node:url'

const SEARCH_TS = 'apps/web/src/lib/search.ts'
const TEXT_TS = 'packages/domain/src/text.ts'

const [repoArg, inputsPath, outPath] = process.argv.slice(2)
if (!repoArg || !inputsPath || !outPath) {
  console.error('Usage: node scripts/make_normaliser_fixtures.mjs <ForgeIt3D checkout> <inputs.json> <golden.json>')
  process.exit(2)
}
const repo = resolve(repoArg)

// search.ts keeps stem(), oneEdit() and SYNONYMS private. A temporary copy exports them too, so the
// originals run unchanged and nothing is edited in the source checkout.
const dir = await mkdtemp(join(tmpdir(), 'dalil-fixtures-'))
try {
  await writeFile(join(dir, 'package.json'), '{"type": "module"}\n')
  const search = await readFile(join(repo, SEARCH_TS), 'utf8')
  await writeFile(join(dir, 'search.ts'), `${search}\nexport { stem, oneEdit, SYNONYMS }\n`)
  await writeFile(join(dir, 'text.ts'), await readFile(join(repo, TEXT_TS), 'utf8'))

  const s = await import(pathToFileURL(join(dir, 'search.ts')).href)
  const t = await import(pathToFileURL(join(dir, 'text.ts')).href)
  const inputs = JSON.parse(await readFile(inputsPath, 'utf8'))

  const git = (...args) => execFileSync('git', ['-C', repo, ...args], { encoding: 'utf8' }).trim()
  const golden = {
    meta: {
      source_repo: basename(repo),
      source_commit: git('rev-parse', 'HEAD'),
      source_files_modified: git('status', '--porcelain', '--', SEARCH_TS, TEXT_TS) !== '',
      source_files: [SEARCH_TS, TEXT_TS],
      node: process.versions.node,
      unicode: process.versions.unicode,
      generated: new Date().toISOString().slice(0, 10),
    },
    synonyms: s.SYNONYMS,
    texts: inputs.texts.map((x) => ({
      input: x,
      normalise: s.normalise(x),
      normaliseForSearch: t.normaliseForSearch(x),
      toWesternDigits: t.toWesternDigits(x),
    })),
    stem: inputs.words.map((w) => ({ input: w, output: s.stem(w) })),
    oneEdit: inputs.pairs.map(([a, b]) => ({ a, b, output: s.oneEdit(a, b) })),
    queryTerms: inputs.queries.map((q) => ({ input: q, output: s.queryTerms(q) })),
  }
  await writeFile(outPath, `${JSON.stringify(golden, null, 2)}\n`)
  console.log(
    `Wrote ${outPath}: ${golden.texts.length} texts, ${golden.stem.length} words, ` +
      `${golden.oneEdit.length} pairs, ${golden.queryTerms.length} queries ` +
      `(${golden.meta.source_repo}@${golden.meta.source_commit.slice(0, 7)})`,
  )
} finally {
  await rm(dir, { recursive: true, force: true })
}
