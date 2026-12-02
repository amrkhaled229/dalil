"""Drafting, review and E0 on synthetic chunks (the text is written for these tests; no WHO text)."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import httpx
import pytest

from dalil.bench import draft, review
from dalil.bench.draft import DraftError, DraftTask, GeminiClient, QuotaExhausted, build_prompt, plan_tasks
from dalil.experiments import e0
from dalil.text.lexicon import DIALECTS, MARKERS, PROMPT_EXAMPLES, dialect_markers, health_synonyms

BODY = " ".join(["تنتقل الحمى عبر البعوض في المناطق الحارة ويجب طلب الرعاية عند ظهور علامات شديدة."] * 5)


def _chunk(sheet: str, i: int, heading: str = "الأعراض", text: str = BODY) -> dict[str, object]:
    cid = f"who:{sheet}#s{i}c0"
    return {"chunk_id": cid, "sheet_id": sheet, "title": "صفحة اختبار", "heading": heading, "text": text,
            "passage": f"صفحة اختبار — {heading}\n{text}"}  # fmt: skip


def _corpus() -> tuple[list[dict[str, object]], dict[str, str]]:
    chunks = [_chunk(f"sheet-{n}", i) for n in range(6) for i in range(3)]
    chunks.append(_chunk("sheet-0", 9, heading="استجابة المنظمة"))  # WHO response: never drafted from
    chunks.append(_chunk("sheet-1", 8, text="نص قصير جداً."))  # too short
    split_of = {"sheet-0": "dev", "sheet-1": "dev", "sheet-2": "test", "sheet-3": "test", "sheet-4": "test"}
    split_of["sheet-5"] = "train"
    return chunks, split_of


# --- planning and prompts --------------------------------------------------------------------------------


def test_plan_drafts_every_dialect_from_dev_and_test_only(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(draft, "CHUNKS_PER_SPLIT", {"dev": 3, "test": 4})
    monkeypatch.setattr(draft, "RED_FLAG_CHUNKS", ("who:sheet-2#s1c0",))
    chunks, split_of = _corpus()
    tasks = plan_tasks(chunks, split_of)
    assert len(tasks) == (3 + 4) * len(DIALECTS)
    assert {t.split for t in tasks} == {"dev", "test"} and "sheet-5" not in {t.sheet_id for t in tasks}
    assert not {"who:sheet-0#s9c0", "who:sheet-1#s8c0"} & {t.chunk_id for t in tasks}
    per_chunk = {t.chunk_id: sorted(x.dialect for x in tasks if x.chunk_id == t.chunk_id) for t in tasks}
    assert all(d == sorted(DIALECTS) for d in per_chunk.values())
    assert {t.chunk_id for t in tasks if t.red_flag} == {"who:sheet-2#s1c0"}
    # Round-robin: both dev sheets give a chunk before either gives a second.
    dev_sheets = [t.sheet_id for t in tasks if t.split == "dev" and t.dialect == "msa"]
    assert set(dev_sheets[:2]) == {"sheet-0", "sheet-1"}
    assert tasks == plan_tasks(chunks, split_of)  # seeded


def test_prompt_follows_the_task() -> None:
    chunk = _chunk("sheet-0", 0)
    task = DraftTask("dev-0001-egy", "who:sheet-0#s0c0", "sheet-0", "dev", "egy", "short", True, True)
    prompt = build_prompt(task, chunk)
    assert "Egyptian Arabic" in prompt and "عايز" in prompt
    assert draft.LENGTH_RULES["short"] in prompt and draft.MISSPELLING_RULE in prompt
    assert "urgent medical care" in prompt and BODY in prompt
    msa = DraftTask("dev-0001-msa", task.chunk_id, task.sheet_id, "dev", "msa", "long", False, False)
    plain = build_prompt(msa, chunk)
    assert "Modern Standard Arabic" in plain and draft.SPELLING_RULE in plain and "urgent" not in plain


# --- Gemini ----------------------------------------------------------------------------------------------


def _gemini(responses: list[httpx.Response]) -> tuple[GeminiClient, list[httpx.Request], list[float]]:
    seen: list[httpx.Request] = []
    sleeps: list[float] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return responses.pop(0)

    http = httpx.Client(transport=httpx.MockTransport(handler))
    return GeminiClient("test-key", http, delay=2.0, sleep=sleeps.append), seen, sleeps


def _ok(payload: dict[str, object]) -> httpx.Response:
    body = {"candidates": [{"content": {"parts": [{"text": json.dumps(payload, ensure_ascii=False)}]}}]}
    return httpx.Response(200, json=body)


def test_gemini_client_sends_json_mode_and_retries() -> None:
    draft_json = {"query": "ابني عنده سخونية اعمل ايه", "answer_span": "طلب الرعاية", "type": "symptom"}
    client, seen, sleeps = _gemini([httpx.Response(429), _ok(draft_json)])
    assert client.generate_json("prompt", draft.RESPONSE_SCHEMA, 0.9) == draft_json
    assert seen[0].headers["x-goog-api-key"] == "test-key" and "key=" not in str(seen[0].url)
    body = json.loads(seen[0].content)
    assert body["generationConfig"]["responseMimeType"] == "application/json"
    assert body["generationConfig"]["temperature"] == 0.9
    assert sleeps == [4.0]  # backed off once


def test_gemini_client_raises_on_bad_responses() -> None:
    client, _, _ = _gemini([httpx.Response(400, text="bad request")])
    with pytest.raises(DraftError, match="400"):
        client.generate_json("p", {}, 0.9)
    client, _, _ = _gemini([httpx.Response(200, json={"candidates": []})])
    with pytest.raises(DraftError, match="no JSON"):
        client.generate_json("p", {}, 0.9)


def test_gemini_client_stops_at_once_when_the_daily_quota_is_used_up(tmp_path: Path) -> None:
    violation = {"quotaId": "GenerateRequestsPerDayPerProjectPerModel-FreeTier", "quotaValue": "20"}
    error = {"error": {"code": 429, "details": [{"@type": "QuotaFailure", "violations": [violation]}]}}
    client, seen, sleeps = _gemini([httpx.Response(429, json=error)] * 3)
    with pytest.raises(QuotaExhausted):
        client.generate_json("p", {}, 0.9)
    assert len(seen) == 1 and sleeps == []  # no retries
    chunks = {"who:sheet-0#s0c0": _chunk("sheet-0", 0)}
    tasks = [DraftTask(f"dev-0001-{d}", "who:sheet-0#s0c0", "sheet-0", "dev", d, "medium", False, False)
             for d in DIALECTS]  # fmt: skip
    with pytest.raises(QuotaExhausted):  # the run stops instead of failing task after task
        draft.draft_queries(tasks, chunks, client, tmp_path / "drafts.jsonl")
    assert len(seen) == 2


def test_drafting_resumes(tmp_path: Path) -> None:
    chunks = {"who:sheet-0#s0c0": _chunk("sheet-0", 0)}
    tasks = [DraftTask(f"dev-0001-{d}", "who:sheet-0#s0c0", "sheet-0", "dev", d, "medium", False, False)
             for d in DIALECTS]  # fmt: skip
    good = {"query": "سؤال اختبار عن الحمى", "answer_span": "طلب الرعاية", "type": "fact"}
    client, _, _ = _gemini([_ok(good), _ok({"query": "", "type": "fact"})])
    out = tmp_path / "drafts.jsonl"
    assert draft.draft_queries(tasks, chunks, client, out, limit=2) == (1, 1)
    client, _, _ = _gemini([_ok(good)] * 3)
    assert draft.draft_queries(tasks, chunks, client, out) == (3, 0)  # the first task is not redone
    rows = [json.loads(line) for line in out.read_text().splitlines()]
    assert sorted(r["task_id"] for r in rows) == sorted(t.task_id for t in tasks)


def test_drafting_stops_after_failures_in_a_row(tmp_path: Path) -> None:
    chunks = {"who:sheet-0#s0c0": _chunk("sheet-0", 0)}
    tasks = [DraftTask(f"dev-0001-{d}", "who:sheet-0#s0c0", "sheet-0", "dev", d, "medium", False, False)
             for d in DIALECTS]  # fmt: skip
    good = {"query": "سؤال اختبار عن الحمى", "answer_span": "طلب الرعاية", "type": "fact"}
    bad = httpx.Response(400, text="overloaded")
    client, seen, _ = _gemini([bad, _ok(good), bad, bad, _ok(good)])
    out = tmp_path / "drafts.jsonl"
    # one failure, a success (the count resets), then two in a row: the fourth task is never tried
    assert draft.draft_queries(tasks, chunks, client, out, max_failures_in_a_row=2) == (1, 3)
    assert len(seen) == 4


# --- lexicon ---------------------------------------------------------------------------------------------


def test_markers_and_lexicon() -> None:
    assert dialect_markers("ابني عنده سخونية من امبارح اعمل ايه")["egy"] == ["سخونيه", "ايه"]
    assert dialect_markers("وش اسوي الحين")["glf"] == ["وش", "الحين"]
    assert dialect_markers("شو بدي اعمل")["lev"] == ["شو", "بدي"]
    assert not any(dialect_markers("ما هي أعراض الحمى عند الأطفال").values())
    synonyms = health_synonyms()
    assert "حمي" in synonyms["سخونيه"] and "سعال" in synonyms["كحه"]
    for dialect, words in PROMPT_EXAMPLES.items():
        assert set(words) <= set(MARKERS[dialect])


# --- review ----------------------------------------------------------------------------------------------


def test_auto_checks_flag_the_protocol_problems() -> None:
    chunk = _chunk("sheet-0", 0)
    passage, text = str(chunk["passage"]), str(chunk["text"])
    checks = review.auto_checks("تنتقل الحمى عبر البعوض", "msa", passage, text, "عبر البعوض")
    assert checks.overlap == 1.0 and "overlap" in checks.flags and "answer-not-in-chunk" not in checks.flags
    assert "msa-with-dialect-words" in review.auto_checks("ايه الحمى", "msa", passage, text, "").flags
    egy = review.auto_checks("ابني عنده سخونية اعمل ايه دلوقتي", "egy", passage, text, "ليس في النص")
    assert egy.markers == ["سخونيه", "ايه", "دلوقتي"] and egy.flags == ["answer-not-in-chunk"]
    assert "under-2-markers" in review.auto_checks("عندي سخونية من يومين", "egy", passage, text, "").flags
    assert "other-dialect" in review.auto_checks("شو بدي اعمل للسخونة", "egy", passage, text, "").flags


def test_review_round_trip(tmp_path: Path) -> None:
    chunks = {
        str(c["chunk_id"]): c for c in [_chunk("sheet-0", 0), _chunk("sheet-0", 1), _chunk("sheet-2", 0)]
    }
    chunks_of_sheet = {"sheet-0": ["who:sheet-0#s0c0", "who:sheet-0#s1c0"], "sheet-2": ["who:sheet-2#s0c0"]}
    base = {
        "split": "test",
        "type": "symptom",
        "red_flag": False,
        "misspelling": False,
        "answer_span": "طلب الرعاية",
    }
    drafts = [
        {**base, "task_id": "test-0001-egy", "chunk_id": "who:sheet-0#s0c0", "dialect": "egy",
         "query": "ابني عنده سخونية اعمل ايه دلوقتي"},
        {**base, "task_id": "test-0001-msa", "chunk_id": "who:sheet-0#s0c0", "dialect": "msa",
         "query": "ماذا أفعل عند ارتفاع حرارة طفلي", "red_flag": True},
        {**base, "task_id": "test-0002-lev", "chunk_id": "who:sheet-2#s0c0", "dialect": "lev",
         "query": "شو بعمل اذا ابني سخن"},
    ]  # fmt: skip
    sheet = tmp_path / "review.csv"
    assert review.write_review_sheet(drafts, chunks, sheet) == 3
    with sheet.open(encoding="utf-8-sig", newline="") as source:
        rows = list(csv.DictReader(source))
    rows[0].update(decision="keep")  # test-0001-egy
    rows[1].update(
        decision="rewrite", final_query="شو لازم أعمل إذا ابني سخن", also_relevant="who:sheet-2#s0c0"
    )
    rows[2].update(decision="drop")
    rows.append(
        {
            **rows[0],
            "query_id": "ooc-0001-egy",
            "bucket": "out-of-corpus",
            "chunk_id": "",
            "decision": "keep",
            "final_query": "ازاي أجدد رخصة العربية",
            "query": "ازاي أجدد رخصة العربية",
        }
    )
    with sheet.open("w", encoding="utf-8-sig", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=review.COLUMNS)
        writer.writeheader()
        writer.writerows(rows)

    queries, qrels, counts = review.import_review(sheet, chunks, chunks_of_sheet)
    assert counts == {"keep": 2, "rewrite": 1, "drop": 1, "undecided": 0}
    by_id = {q["query_id"]: q for q in queries}
    assert by_id["test-0001-egy"]["source"] == "llm-drafted"
    assert by_id["test-0001-msa"]["source"] == "llm-drafted, edited"
    assert by_id["test-0001-msa"]["red_flag"] is True
    assert by_id["test-0001-msa"]["expected_behaviour"] == "seek-urgent-care"
    start, end = by_id["test-0001-egy"]["answer_start"], by_id["test-0001-egy"]["answer_end"]
    assert BODY[start:end] == "طلب الرعاية"  # offsets, not text
    assert qrels["test-0001-egy"] == {"who:sheet-0#s0c0": 2, "who:sheet-0#s1c0": 1}
    assert qrels["test-0001-msa"] == {"who:sheet-0#s0c0": 2, "who:sheet-0#s1c0": 1, "who:sheet-2#s0c0": 2}
    assert "ooc-0001-egy" in by_id and "ooc-0001-egy" not in qrels  # abstention test, no relevant chunk
    review.write_queries(tmp_path / "queries.jsonl", queries)
    assert len(review.read_queries(tmp_path / "queries.jsonl")) == 3


# --- E0 --------------------------------------------------------------------------------------------------


def test_e0_runs_the_ladder_and_reports_the_gap(tmp_path: Path) -> None:
    passages = {
        "who:a#s0c0": "تنتقل الحمى عبر البعوض في المناطق الحارة",
        "who:b#s0c0": "ينتشر السعال في الشتاء بين الأطفال",
    }
    queries = [
        {"query_id": "q-msa", "query": "الحمى والبعوض", "dialect": "msa", "split": "test"},
        {"query_id": "q-egy", "query": "السخونية", "dialect": "egy", "split": "test"},
        {"query_id": "q-glf", "query": "الكحة", "dialect": "glf", "split": "test"},
        {"query_id": "q-lev", "query": "سعلة بالشتي", "dialect": "lev", "split": "test"},
    ]
    qrels = {"q-msa": {"who:a#s0c0": 2}, "q-egy": {"who:a#s0c0": 2}, "q-glf": {"who:b#s0c0": 2},
             "q-lev": {"who:b#s0c0": 2}}  # fmt: skip
    runs = e0.run_systems(passages, queries)
    metrics, rows = e0.evaluate(runs, qrels, queries)
    raw, lexicon = metrics["bm25-1-raw"], metrics["bm25-2d-lexicon"]
    assert raw["dialect"]["msa"]["ndcg@10"] == 1.0 and raw["dialect"]["egy"]["ndcg@10"] == 0.0
    assert lexicon["dialect"]["egy"]["ndcg@10"] == 1.0  # سخونية → حمى
    assert lexicon["dialect_gap_ndcg@10"] < raw["dialect_gap_ndcg@10"]
    assert len(rows) == len(e0.LADDER) * len(queries)
    manifest = tmp_path / "manifest.jsonl"
    manifest.write_text("{}\n")
    e0.write_results(tmp_path / "e0", runs, metrics, rows, split="test", n_queries=4, manifest=manifest,
                     repo=tmp_path)  # fmt: skip
    assert {p.name for p in (tmp_path / "e0").iterdir()} == {
        "run.json",
        "metrics.json",
        "per_query.jsonl",
        "runs",
    }
    assert "bm25-2c-typo" in e0.summary_table(metrics)


# --- the protocol document -------------------------------------------------------------------------------


def test_protocol_document_matches_the_code() -> None:
    from dalil.text.lexicon import HEALTH_TERMS

    doc = (Path(__file__).parent.parent / "docs" / "query_protocol.md").read_text(encoding="utf-8")
    assert draft.PROMPT_TEMPLATE.strip() in doc
    for rule in (
        draft.DIALECT_RULES["msa"],
        *draft.LENGTH_RULES.values(),
        draft.MISSPELLING_RULE,
        draft.SPELLING_RULE,
        draft.RED_FLAG_RULE.removeprefix("\n- "),
    ):
        assert rule in doc, rule
    for dialect in ("egy", "glf", "lev"):
        assert "، ".join(MARKERS[dialect]) in doc
        assert "، ".join(PROMPT_EXAMPLES[dialect]) in doc
    for t in HEALTH_TERMS:
        cells = (t.concept, *("، ".join(forms) for forms in (t.msa, t.egy, t.glf, t.lev)))
        assert "| " + " | ".join(cells) + " |" in doc, t.concept
    assert f"{len(draft.RED_FLAG_CHUNKS)} chunks were picked by hand" in doc
