"""Draft candidate benchmark queries with Gemini, offline, from dev and test chunks.

The protocol is `docs/query_protocol.md`. In short: sample ≈105 chunks from dev and test sheets (one sheet
at a time, so topics spread; a few chunks about urgent care for the safety slice), and draft one query per
chunk in each of MSA, Egyptian, Gulf and Levantine Arabic, each in its own call, so the dialect gap is
measured on the same information needs. Each call is given a length and, for about one in five, a misspelling
to include.

Gemini is used offline only (its terms bar medical advice): drafts are reviewed by a person before any becomes
a benchmark query, and nothing here is served to users. The plan (`draft_tasks.jsonl`, IDs only) is released;
the drafts carry quotes from WHO passages, so they stay in `data/interim/`.
"""

from __future__ import annotations

import json
import logging
import random
import re
import time
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path

import httpx

from dalil.text.lexicon import DIALECT_NAMES, DIALECTS, PROMPT_EXAMPLES

log = logging.getLogger(__name__)

MODEL = "gemini-4-hydrogen"
TEMPERATURE = 0.9
SEED = 13
CHUNKS_PER_SPLIT = {"dev": 21, "test": 84}  # x 4 dialects ≈ 420 drafts → ≈300 queries after review
# The safety slice: passages where the right answer is "get care now", picked by hand from dev and test
# sheets (keyword cues such as "على الفور" also match "white phosphorus ignites at once"). x 4 = 36 drafts.
RED_FLAG_CHUNKS = (
    "who:child-mortality-under-5-years#s3c0",  # dev: when to seek care for a sick child
    "who:newborn-mortality#s4c0",  # dev: urgent care for newborns
    "who:animal-bites#s2c0",  # snakebite: care at once
    "who:cholera#s2c0",  # watery diarrhoea that can kill within hours
    "who:dengue-and-severe-dengue#s2c0",  # warning signs of severe dengue
    "who:diarrhoeal-disease#s3c0",  # dehydration
    "who:epilepsy#s2c0",  # seizures
    "who:rabies#s0c0",  # a bite from a possibly rabid animal
    "who:tetanus#s3c0",  # tetanus is a medical emergency
)
MIN_CHUNK_WORDS = 40
LENGTH_WEIGHTS = {"short": 0.35, "medium": 0.45, "long": 0.20}
MISSPELLING_RATE = 0.2
QUERY_TYPES = ("fact", "symptom", "prevention", "treatment", "when_to_seek_care")

# "WHO response" sections describe WHO's work, which is not what people search for.
_SKIP_HEADING = re.compile("استجابة")


@dataclass(frozen=True)
class DraftTask:
    task_id: str  # also the query ID: "test-0042-egy"
    chunk_id: str
    sheet_id: str
    split: str
    dialect: str
    length: str
    misspelling: bool
    red_flag: bool


def _eligible(chunk: Mapping[str, object]) -> bool:
    long_enough = len(str(chunk["text"]).split()) >= MIN_CHUNK_WORDS
    return long_enough and not _SKIP_HEADING.search(str(chunk["heading"]))


def plan_tasks(
    chunks: Sequence[Mapping[str, object]], split_of: Mapping[str, str], seed: int = SEED
) -> list[DraftTask]:
    """The drafting tasks, reproducible from the corpus and the split."""
    rng = random.Random(seed)
    tasks: list[DraftTask] = []
    for split in ("dev", "test"):
        pool = [c for c in chunks if split_of[str(c["sheet_id"])] == split and _eligible(c)]
        pool.sort(key=lambda c: str(c["chunk_id"]))
        chosen: list[tuple[Mapping[str, object], bool]] = []
        used_sheets: set[str] = set()

        for chunk in pool:
            if chunk["chunk_id"] in RED_FLAG_CHUNKS:
                chosen.append((chunk, True))
                used_sheets.add(str(chunk["sheet_id"]))

        by_sheet: dict[str, list[Mapping[str, object]]] = {}
        taken = {str(c["chunk_id"]) for c, _ in chosen}
        for chunk in pool:
            if str(chunk["chunk_id"]) not in taken:
                by_sheet.setdefault(str(chunk["sheet_id"]), []).append(chunk)
        sheets = sorted(by_sheet)
        rng.shuffle(sheets)
        for sheet in sheets:
            rng.shuffle(by_sheet[sheet])
        # Round-robin: every sheet gives a chunk before any sheet gives a second.
        order = sorted(sheets, key=lambda s: s in used_sheets)  # sheets with no red-flag chunk go first
        while len(chosen) < CHUNKS_PER_SPLIT[split] and any(by_sheet[s] for s in order):
            for sheet in order:
                if len(chosen) == CHUNKS_PER_SPLIT[split]:
                    break
                if by_sheet[sheet]:
                    chosen.append((by_sheet[sheet].pop(), False))

        for n, (chunk, red_flag) in enumerate(chosen, 1):
            for dialect in DIALECTS:
                length = rng.choices(list(LENGTH_WEIGHTS), weights=list(LENGTH_WEIGHTS.values()))[0]
                tasks.append(
                    DraftTask(
                        task_id=f"{split}-{n:04d}-{dialect}",
                        chunk_id=str(chunk["chunk_id"]),
                        sheet_id=str(chunk["sheet_id"]),
                        split=split,
                        dialect=dialect,
                        length=length,
                        misspelling=rng.random() < MISSPELLING_RATE,
                        red_flag=red_flag,
                    )
                )
    return tasks


# --- the prompt ------------------------------------------------------------------------------------------

PROMPT_TEMPLATE = """\
You are helping to build a test set for Arabic health-information search. The passage below comes from a \
WHO fact sheet in Arabic.

Write one question that a layperson might type into a search box when they need the information in this \
passage. {dialect_rule}

Rules:
- Use everyday words, not the passage's own terms. For example, people write "سخونية" or "حرارة", not "الحمى".
- The passage must answer the question.
- No request for a diagnosis, no medicine doses, and no personal details (no names, no places).
- Length: {length_rule}
- {spelling_rule}{red_flag_rule}

Return JSON with:
- "query": the question
- "answer_span": the shortest exact quote from the passage that answers it
- "type": one of "fact", "symptom", "prevention", "treatment", "when_to_seek_care"

Fact sheet: {title}
Section: {heading}
Passage:
\"\"\"
{text}
\"\"\"
"""

DIALECT_RULES = {
    "msa": (
        "Write it in plain Modern Standard Arabic, the way an ordinary person writes MSA in a search box: "
        "simple words, not the passage's formal phrasing."
    ),
    **{
        d: (
            f"Write it in {DIALECT_NAMES[d]} as people actually type it, using everyday {DIALECT_NAMES[d]} "
            f"words such as {'، '.join(PROMPT_EXAMPLES[d])}. It must read as {DIALECT_NAMES[d]} throughout: "
            "Modern Standard Arabic with one dialect word added is wrong."
        )
        for d in ("egy", "glf", "lev")
    },
}
LENGTH_RULES = {
    "short": "3 to 6 words, like a keyword search.",
    "medium": "7 to 12 words.",
    "long": "13 to 20 words, for example a worried message that describes the situation.",
}
MISSPELLING_RULE = (
    "Include exactly one natural misspelling, such as a missing hamza (اذا for إذا), ه for ة, ي for ى, "
    "or a dropped letter."
)
SPELLING_RULE = "Spell the words the way most people would."
RED_FLAG_RULE = (
    "\n- The question must describe a situation in which someone needs urgent medical care, written the "
    'way a worried person would write it. Its type is "when_to_seek_care".'
)

RESPONSE_SCHEMA = {
    "type": "OBJECT",
    "properties": {
        "query": {"type": "STRING"},
        "answer_span": {"type": "STRING"},
        "type": {"type": "STRING", "enum": list(QUERY_TYPES)},
    },
    "required": ["query", "answer_span", "type"],
}


def build_prompt(task: DraftTask, chunk: Mapping[str, object]) -> str:
    return PROMPT_TEMPLATE.format(
        dialect_rule=DIALECT_RULES[task.dialect],
        length_rule=LENGTH_RULES[task.length],
        spelling_rule=MISSPELLING_RULE if task.misspelling else SPELLING_RULE,
        red_flag_rule=RED_FLAG_RULE if task.red_flag else "",
        title=chunk["title"],
        heading=chunk["heading"],
        text=chunk["text"],
    )


# --- Gemini ----------------------------------------------------------------------------------------------


class DraftError(Exception):
    """Gemini gave no usable draft."""


class QuotaExhausted(DraftError):
    """The daily request quota is used up: retrying before it resets (midnight Pacific) is pointless."""


def _daily_quota_hit(response: httpx.Response) -> bool:
    try:
        details = response.json()["error"]["details"]
    except (ValueError, KeyError, TypeError):
        return False
    return any(
        "PerDay" in str(violation.get("quotaId", ""))
        for detail in details
        if isinstance(detail, dict)
        for violation in detail.get("violations", [])
    )


class GeminiClient:
    """generateContent over REST with JSON output; waits between calls and backs off on 429/5xx."""

    URL = "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
    RETRY = frozenset({429, 500, 502, 503, 504})

    def __init__(
        self,
        api_key: str,
        client: httpx.Client,
        model: str = MODEL,
        delay: float = 6.0,
        max_retries: int = 4,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self._key = api_key
        self.client, self.model, self.delay = client, model, delay
        self.max_retries, self.sleep = max_retries, sleep
        self._calls = 0

    def generate_json(
        self, prompt: str, schema: Mapping[str, object], temperature: float
    ) -> dict[str, object]:
        body = {
            "contents": [{"role": "user", "parts": [{"text": prompt}]}],
            "generationConfig": {
                "temperature": temperature,
                "responseMimeType": "application/json",
                "responseSchema": schema,
            },
        }
        for attempt in range(self.max_retries + 1):
            if self._calls:
                self.sleep(self.delay * (2**attempt if attempt else 1))
            self._calls += 1
            url = self.URL.format(model=self.model)
            response = self.client.post(url, headers={"x-goog-api-key": self._key}, json=body, timeout=90)
            if response.status_code == 429 and _daily_quota_hit(response):
                raise QuotaExhausted(f"the daily request quota for {self.model} is used up")
            if response.status_code in self.RETRY and attempt < self.max_retries:
                log.warning("Gemini returned %d, retrying", response.status_code)
                continue
            if response.status_code != 200:
                raise DraftError(f"Gemini returned {response.status_code}: {response.text[:300]}")
            try:
                text = response.json()["candidates"][0]["content"]["parts"][0]["text"]
                parsed = json.loads(text)
            except (KeyError, IndexError, ValueError) as error:
                raise DraftError(f"no JSON draft in the response: {error}") from error
            if not isinstance(parsed, dict):
                raise DraftError("the draft is not a JSON object")
            return parsed
        raise DraftError("Gemini kept returning errors")


def _done(path: Path) -> set[str]:
    if not path.exists():
        return set()
    return {json.loads(line)["task_id"] for line in path.read_text(encoding="utf-8").splitlines() if line}


def draft_queries(
    tasks: Iterable[DraftTask],
    chunks: Mapping[str, Mapping[str, object]],
    client: GeminiClient,
    out_path: Path,
    limit: int | None = None,
    max_failures_in_a_row: int = 3,
) -> tuple[int, int]:
    """Draft every task not yet in `out_path` (so an interrupted run resumes). Returns (drafted, failed).

    Stops early after `max_failures_in_a_row` failures in a row: by then the model is usually overloaded, and
    each further task would spend minutes backing off. Rerun later to carry on."""
    done = _done(out_path)
    todo = [t for t in tasks if t.task_id not in done][:limit]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    drafted = failed = in_a_row = 0
    with out_path.open("a", encoding="utf-8") as out:
        for i, task in enumerate(todo, 1):
            try:
                prompt = build_prompt(task, chunks[task.chunk_id])
                result = client.generate_json(prompt, RESPONSE_SCHEMA, TEMPERATURE)
                query = str(result["query"]).strip()
                if not query or result.get("type") not in QUERY_TYPES:
                    raise DraftError(f"incomplete draft: {result}")
            except QuotaExhausted:
                raise  # every later task would fail too; what is drafted so far is already saved
            except (DraftError, KeyError, httpx.HTTPError) as error:
                failed += 1
                in_a_row += 1
                log.warning("task %s failed: %s", task.task_id, error)
                if in_a_row >= max_failures_in_a_row:
                    log.warning("stopping after %d failures in a row; rerun later to carry on", in_a_row)
                    break
                continue
            in_a_row = 0
            row = {
                **asdict(task),
                "query": query,
                "answer_span": str(result.get("answer_span", "")).strip(),
                "type": result["type"],
                "model": client.model,
                "temperature": TEMPERATURE,
                "drafted_at": datetime.now(UTC).isoformat(timespec="seconds"),
            }
            out.write(json.dumps(row, ensure_ascii=False) + "\n")
            out.flush()
            drafted += 1
            if i % 20 == 0 or i == len(todo):
                log.info("drafted %d/%d", i, len(todo))
    return drafted, failed


def read_tasks(path: Path) -> list[DraftTask]:
    return [DraftTask(**json.loads(line)) for line in path.read_text(encoding="utf-8").splitlines() if line]


def write_tasks(path: Path, tasks: Iterable[DraftTask]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(asdict(t)) + "\n" for t in tasks), encoding="utf-8")
