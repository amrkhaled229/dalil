"""Corpus pipeline on synthetic WHO-shaped pages (tests/fixtures/who_sample; no WHO text is committed)."""

from __future__ import annotations

import json
from pathlib import Path

import httpx
import pytest

from dalil.corpus.build import CorpusPaths, build_corpus, corpus_stats, fetch_corpus, verify, write_outputs
from dalil.corpus.chunk import chunk_sheet
from dalil.corpus.fetch import PageMeta, PoliteFetcher, RawCache, RobotsDisallowed, make_client, user_agent
from dalil.corpus.who import LISTING_URL, discover, parse, sheet_id_from_url

SAMPLE = Path(__file__).parent / "fixtures" / "who_sample"
LISTING = (SAMPLE / "listing.html").read_text(encoding="utf-8")
FEVER = (SAMPLE / "test-fever.html").read_text(encoding="utf-8")
FEVER_URL = "https://www.who.int/ar/news-room/fact-sheets/detail/test-fever"
DIABETES_URL = "https://www.who.int/ar/news-room/fact-sheets/detail/test-diabetes"
OLD = (SAMPLE / "test-old-template.html").read_text(encoding="utf-8")
OLD_URL = "https://www.who.int/ar/news-room/fact-sheets/detail/test-old-template"


# --- parsing -------------------------------------------------------------------------------------------


OTHER_URLS = [
    "https://www.who.int/ar/news-room/fact-sheets/detail/community-based-health-insurance-CBHI",
    "https://www.who.int/ar/news-room/fact-sheets/detail/guillain-barr%C3%A9-syndrome",
    "https://www.who.int/ar/news-room/fact-sheets/detail/influenza-(seasonal)",
]


def test_discover_keeps_only_arabic_fact_sheets_once() -> None:
    # Sorted by sheet ID; slugs with capitals, parentheses or accents are kept, percent-encoded.
    assert discover(LISTING) == [*OTHER_URLS, DIABETES_URL, FEVER_URL]


@pytest.mark.parametrize(
    ("url", "sheet_id"),
    [
        (FEVER_URL, "test-fever"),
        ("https://www.who.int/ar/news-room/fact-sheets/detail/influenza-(seasonal)", "influenza-seasonal"),
        (
            "https://www.who.int/ar/news-room/fact-sheets/detail/guillain-barr%C3%A9-syndrome",
            "guillain-barre-syndrome",
        ),
        (
            "https://www.who.int/ar/news-room/fact-sheets/detail/community-based-health-insurance-CBHI",
            "community-based-health-insurance-cbhi",
        ),
        ("https://www.who.int/news-room/fact-sheets/detail/test-fever", None),
        ("https://www.who.int/ar/news-room/fact-sheets", None),
    ],
)
def test_sheet_ids_are_ascii_slugs(url: str, sheet_id: str | None) -> None:
    assert sheet_id_from_url(url) == sheet_id


def test_discover_refuses_two_slugs_with_one_id() -> None:
    html = (
        '<a href="/ar/news-room/fact-sheets/detail/rsv">a</a>'
        '<a href="/ar/news-room/fact-sheets/detail/RSV">b</a>'
    )
    with pytest.raises(ValueError, match="'rsv'"):
        discover(html)


def test_parse_reads_title_date_and_sections() -> None:
    sheet = parse(FEVER, FEVER_URL)
    assert sheet.sheet_id == "test-fever"
    assert sheet.title == "الحُمّى عند الأطفال"
    assert sheet.year == 2024
    assert sheet.url_en == "https://www.who.int/news-room/fact-sheets/detail/test-fever"
    # The empty heading and the body-less "المراجع" heading make no sections; the nav outside the article
    # is ignored.
    assert [s.heading for s in sheet.sections] == ["حقائق أساسية", "لمحة عامة", "متى يجب طلب الرعاية؟"]


def test_parse_builds_the_canonical_text() -> None:
    sheet = parse(FEVER, FEVER_URL)
    first, second, third = (sheet.text[s.start : s.end].split("\n") for s in sheet.sections)
    # A <p> inside an <li> is not repeated; list items start with "- ".
    assert first == [
        "- الحمى علامة على أن الجسم يقاوم العدوى.",
        "- معظم نوبات الحمى عند الأطفال تزول خلال ثلاثة أيام.",
    ]
    # Runs of spaces and no-break spaces collapse; an <h3> stays a line inside its section.
    assert second[0] == "ترتفع حرارة الجسم عادة استجابة للعدوى."
    assert second[1] == "يمكن قياس الحرارة بميزان رقمي في الفم أو تحت الإبط."
    assert second[2] == "متى تكون الحمى مرتفعة؟"
    # Table rows join their cells.
    assert third[-2:] == ["العمر | الحرارة", "أقل من 3 أشهر | 38 فأكثر"]
    assert sheet.text.startswith("حقائق أساسية\n- الحمى")
    assert "\n\nلمحة عامة\n" in sheet.text
    assert sheet.coverage > 0.9


def test_section_lines_point_into_the_text() -> None:
    sheet = parse(FEVER, FEVER_URL)
    for section in sheet.sections:
        body = sheet.text[section.start : section.end]
        assert [sheet.text[s:e] for s, e in section.lines] == body.split("\n")


def test_parse_reads_wholly_bold_paragraphs_as_headings() -> None:
    sheet = parse(OLD, OLD_URL)
    assert [s.heading for s in sheet.sections] == ["حقائق رئيسية", "الأعراض", "العلاج"]
    facts, symptoms, _ = (sheet.text[s.start : s.end].split("\n") for s in sheet.sections)
    # A bold list item, a bold lead-in ending in ":" and a partly bold paragraph are lines, not headings.
    assert facts[0] == "- هذه حقيقة أولى مكتوبة للاختبار بخط عريض."
    assert symptoms == [
        "تشمل الأعراض الشائعة ما يلي:",
        "- صداع خفيف؛",
        "- تعب عام.",
        "تظهر الأعراض عادة بعد يومين.",
        "PM2.5 | 10",  # a little Latin script inside Arabic content stays
    ]


def test_parse_leaves_out_references_citations_and_separators() -> None:
    sheet = parse(OLD, OLD_URL)
    treatment = sheet.sections[-1]
    # A citation with no references marker before it is dropped as a Latin-script line; from the marker
    # ("ا لمرجعان", stray space and all) to the end of the article, everything is dropped.
    assert sheet.text[treatment.start : treatment.end] == "تكفي الراحة وشرب السوائل في معظم الحالات."
    assert "---" not in sheet.text and "Journal" not in sheet.text and "ملاحظة" not in sheet.text
    # Words left out on purpose don't count as missed.
    assert sheet.coverage == pytest.approx(1.0, abs=0.02)


def test_parse_splits_blocks_that_hold_headings_or_several_blocks() -> None:
    # An unclosed <li> swallows the rest of the page (as on some live pages), and a list item may hold a
    # whole sub-section. Neither may collapse into one line.
    html = (
        '<h1>صفحة اختبار</h1><article class="sf-detail-body-wrapper"><div>'
        "<h2>حقائق رئيسية</h2><ul><li>حقيقة أولى للاختبار.</li><li>حقيقة ثانية للاختبار."
        "<h2>لمحة عامة</h2><p>فقرة أولى للاختبار.</p>"
        "<ul><li><strong>موضوع فرعي</strong><p>شرح أول للموضوع.</p><p>شرح ثان للموضوع.</p></li></ul>"
        "</div></article>"
    )
    sheet = parse(html, FEVER_URL)
    assert [s.heading for s in sheet.sections] == ["حقائق رئيسية", "لمحة عامة"]
    facts, overview = (sheet.text[s.start : s.end].split("\n") for s in sheet.sections)
    assert facts == ["- حقيقة أولى للاختبار.", "- حقيقة ثانية للاختبار."]
    assert overview == ["فقرة أولى للاختبار.", "- موضوع فرعي", "شرح أول للموضوع.", "شرح ثان للموضوع."]
    assert sheet.coverage == pytest.approx(1.0, abs=0.02)


def test_parse_keeps_loose_text_and_uses_h3_when_a_page_has_no_h2() -> None:
    html = (
        '<h1>صفحة اختبار</h1><article class="sf-detail-body-wrapper"><div>'
        "<h3>النوع الأول</h3><div>نص أول خارج أي فقرة. <span>وجملة ثانية فيه.</span></div>"
        "<h3>النوع الثاني</h3><div>سطر أول<br>سطر ثان</div><p>فقرة عادية.</p>"
        "</div></article>"
    )
    sheet = parse(html, FEVER_URL)
    assert [s.heading for s in sheet.sections] == ["النوع الأول", "النوع الثاني"]
    first, second = (sheet.text[s.start : s.end].split("\n") for s in sheet.sections)
    assert first == ["نص أول خارج أي فقرة. وجملة ثانية فيه."]  # inline markup continues the line
    assert second == ["سطر أول", "سطر ثان", "فقرة عادية."]
    assert sheet.coverage == pytest.approx(1.0, abs=0.02)


def test_parse_drops_short_link_only_lines() -> None:
    html = (
        '<h1>صفحة اختبار</h1><article class="sf-detail-body-wrapper"><div><h2>لمحة عامة</h2>'
        "<p>فقرة عن الموضوع فيها <a href='/x'>رابط داخلي</a> ضمن الجملة.</p>"
        "<p><a href='/ar/news-room/fact-sheets/detail/y'>صحيفة وقائع عن موضوع آخر</a></p>"
        "<ul><li><a href='/z'>معلومات إضافية</a></li></ul>"
        "<p><a href='/w'>هذه جملة طويلة كلها رابط ولكنها تحمل معلومة كاملة عن الموضوع"
        " ولذلك تبقى في النص.</a></p>"
        "</div></article>"
    )
    sheet = parse(html, FEVER_URL)
    assert sheet.text.split("\n")[1:] == [
        "فقرة عن الموضوع فيها رابط داخلي ضمن الجملة.",
        "هذه جملة طويلة كلها رابط ولكنها تحمل معلومة كاملة عن الموضوع ولذلك تبقى في النص.",
    ]


def test_parse_rejects_other_urls() -> None:
    with pytest.raises(ValueError):
        parse(FEVER, "https://www.who.int/news-room/fact-sheets/detail/test-fever")


# --- chunking ------------------------------------------------------------------------------------------


@pytest.mark.parametrize("max_words", [5, 8, 20, 180])
def test_chunks_are_spans_of_the_text_within_one_section(max_words: int) -> None:
    sheet = parse(FEVER, FEVER_URL)
    chunks = chunk_sheet(sheet, max_words)
    for chunk in chunks:
        section = sheet.sections[chunk.section_index]
        assert chunk.text == sheet.text[chunk.start : chunk.end]
        assert section.start <= chunk.start < chunk.end <= section.end
        assert chunk.n_words <= max_words
        assert chunk.chunk_id == f"who:test-fever#s{chunk.section_index}c{chunk.chunk_index}"
    # Nothing is lost: every word of every section is in exactly one chunk, in order.
    for section in sheet.sections:
        in_section = [c for c in chunks if c.section_index == section.index]
        assert " ".join(c.text for c in in_section).split() == sheet.text[section.start : section.end].split()


def test_long_paragraphs_split_at_sentence_ends_first() -> None:
    sheet = parse(FEVER, FEVER_URL)
    texts = [c.text for c in chunk_sheet(sheet, max_words=10) if c.section_index == 2]
    # The 13-word first sentence is the only one cut mid-sentence; later chunks start at sentence ends, and
    # short pieces are packed with what follows.
    assert texts == [
        "اطلب الرعاية فوراً إذا ظهرت تشنجات أو طفح جلدي لا",
        "يختفي عند الضغط.",
        "اطلبها أيضاً إذا كان الطفل أصغر من ثلاثة أشهر!",
        "هل يشرب الطفل السوائل؟ راقب ذلك جيداً.\nالعمر | الحرارة",
        "أقل من 3 أشهر | 38 فأكثر",
    ]


def test_passage_carries_title_and_heading() -> None:
    chunk = chunk_sheet(parse(FEVER, FEVER_URL))[0]
    assert chunk.passage.startswith("الحُمّى عند الأطفال — حقائق أساسية\n- الحمى")


def test_chunking_is_deterministic() -> None:
    sheet = parse(FEVER, FEVER_URL)
    assert chunk_sheet(sheet, 8) == chunk_sheet(parse(FEVER, FEVER_URL), 8)


# --- fetching ------------------------------------------------------------------------------------------


class FakeClock:
    def __init__(self) -> None:
        self.now = 0.0
        self.sleeps: list[float] = []

    def sleep(self, seconds: float) -> None:
        self.sleeps.append(seconds)
        self.now += seconds

    def clock(self) -> float:
        return self.now


def make_fetcher(handler, clock: FakeClock, **kwargs) -> PoliteFetcher:
    client = make_client(transport=httpx.MockTransport(handler))
    return PoliteFetcher(client, delay=5.0, sleep=clock.sleep, clock=clock.clock, **kwargs)


def site(robots: str = "User-agent: *\nAllow: /\n", pages: dict[str, str] | None = None):
    pages = pages if pages is not None else {LISTING_URL: LISTING, FEVER_URL: FEVER}
    calls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        calls.append(url)
        assert request.headers["user-agent"].startswith("DalilResearchFetcher/")
        if url.endswith("/robots.txt"):
            return httpx.Response(200, text=robots)
        if url in pages:
            return httpx.Response(200, text=pages[url], headers={"content-type": "text/html"})
        return httpx.Response(404)

    return handler, calls


def test_user_agent_adds_contact_only_when_set() -> None:
    assert "contact" not in user_agent()
    assert user_agent("me@example.org").endswith("; contact: me@example.org)")


def test_fetcher_waits_between_requests() -> None:
    handler, _ = site()
    clock = FakeClock()
    fetcher = make_fetcher(handler, clock)
    fetcher.get(LISTING_URL)
    fetcher.get(FEVER_URL)
    # robots.txt, then the listing, then the sheet: each waits for the previous request's 5 s.
    assert clock.sleeps == [5.0, 5.0]


def test_fetcher_obeys_robots() -> None:
    handler, calls = site(robots="User-agent: DalilResearchFetcher\nDisallow: /ar/\n")
    fetcher = make_fetcher(handler, FakeClock())
    with pytest.raises(RobotsDisallowed):
        fetcher.get(FEVER_URL)
    assert calls == ["https://www.who.int/robots.txt"]


def test_fetcher_retries_transient_errors() -> None:
    attempts = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        if str(request.url).endswith("/robots.txt"):
            return httpx.Response(404)
        attempts["n"] += 1
        return (
            httpx.Response(503, headers={"retry-after": "7"})
            if attempts["n"] == 1
            else httpx.Response(200, text=FEVER)
        )

    clock = FakeClock()
    html, meta = make_fetcher(handler, clock).get(FEVER_URL)
    assert html == FEVER and meta.status == 200 and attempts["n"] == 2
    assert 7.0 in clock.sleeps


def test_fetch_corpus_uses_the_cache_and_records_failures(tmp_path: Path) -> None:
    handler, calls = site()  # only test-fever exists; the other four listed sheets return 404
    cache = RawCache(tmp_path / "raw")
    report = fetch_corpus(make_fetcher(handler, FakeClock()), cache)
    assert (report.listed, report.fetched, report.cached) == (5, 1, 0)
    assert list(report.failures) == [*OTHER_URLS, DIABETES_URL]
    assert cache.entries() == ["_listing", "test-fever"]

    calls.clear()
    again = fetch_corpus(make_fetcher(handler, FakeClock()), cache)
    assert (again.fetched, again.cached) == (0, 1)
    assert FEVER_URL not in calls  # served from the cache


# --- build, manifest and verify ------------------------------------------------------------------------


def _cached_corpus(tmp_path: Path) -> tuple[CorpusPaths, RawCache]:
    paths = CorpusPaths(tmp_path / "data")
    cache = RawCache(paths.raw)
    meta = PageMeta(FEVER_URL, FEVER_URL, 200, "text/html", "2026-12-02T10:00:00+00:00", "x")
    cache.write("test-fever", FEVER, meta)
    cache.write("_listing", LISTING, PageMeta(LISTING_URL, LISTING_URL, 200, "text/html", "2026-12-02", "y"))
    return paths, cache


def test_build_writes_a_manifest_without_source_text(tmp_path: Path) -> None:
    paths, cache = _cached_corpus(tmp_path)
    sheets, chunks, _ = build_corpus(cache, max_words=20)
    write_outputs(paths, sheets, chunks, corpus_stats(sheets, chunks, cache, 20))

    manifest = [json.loads(line) for line in paths.manifest.read_text(encoding="utf-8").splitlines()]
    assert [row["chunk_id"] for row in manifest] == [c.chunk_id for c in chunks]
    public = paths.manifest.read_text(encoding="utf-8") + paths.sheets_public.read_text(encoding="utf-8")
    assert "الحمى" not in public and "text" not in manifest[0]
    stats = json.loads(paths.meta.read_text(encoding="utf-8"))
    assert stats["sheets_listed"] == 5 and stats["sheets_built"] == 1 and stats["chunks"] == len(chunks)
    # The interim files (gitignored) do carry the text, for indexing.
    assert "الحمى" in paths.chunks_text.read_text(encoding="utf-8")


def test_verify_passes_on_a_rebuild_and_catches_drift(tmp_path: Path) -> None:
    paths, cache = _cached_corpus(tmp_path)
    sheets, chunks, _ = build_corpus(cache, max_words=20)
    write_outputs(paths, sheets, chunks, corpus_stats(sheets, chunks, cache, 20))
    assert verify(paths, cache) == []

    html, meta = cache.read("test-fever")
    cache.write("test-fever", html.replace("ثلاثة أيام", "أربعة أيام"), meta)
    assert verify(paths, cache) == ["changed: who:test-fever#s0c0"]


def test_build_skips_and_records_pages_without_an_article_body(tmp_path: Path) -> None:
    paths, cache = _cached_corpus(tmp_path)
    # A removed sheet: the page still has a title, but WHO serves no article body.
    gone_url = "https://www.who.int/ar/news-room/fact-sheets/detail/test-removed"
    gone = "<html><body><h1>صفحة اختبار محذوفة</h1><p>هذه الصفحة لم تعد متاحة.</p></body></html>"
    cache.write("test-removed", gone, PageMeta(gone_url, gone_url, 200, "text/html", "2026-12-02", "z"))

    sheets, chunks, parse_failures = build_corpus(cache, max_words=20)
    assert [s.sheet_id for s in sheets] == ["test-fever"]
    assert list(parse_failures) == ["test-removed"] and "no article body" in parse_failures["test-removed"]

    write_outputs(paths, sheets, chunks, corpus_stats(sheets, chunks, cache, 20, parse_failures))
    stats = json.loads(paths.meta.read_text(encoding="utf-8"))
    assert stats["sheets_built"] == 1 and list(stats["parse_failures"]) == ["test-removed"]
    assert verify(paths, cache) == []
