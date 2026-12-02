"""WHO Arabic fact sheets: find them on the listing page and turn each page into a `Sheet`.

A sheet's canonical text is built the same way every time from the page's article body, so chunk offsets and
hashes recorded in the public manifest can be checked by anyone who fetches the same page.
"""

from __future__ import annotations

import hashlib
import re
import unicodedata
from dataclasses import dataclass, field
from urllib.parse import quote, unquote, urljoin, urlsplit

from bs4 import BeautifulSoup, NavigableString, Tag

BASE_URL = "https://www.who.int"
LISTING_URL = f"{BASE_URL}/ar/news-room/fact-sheets"
# Slugs may hold parentheses, capitals and accents: "influenza-(seasonal)", "guillain-barré-syndrome".
DETAIL_PATH = re.compile(r"^/ar/news-room/fact-sheets/detail/([^/]+)/?$")

# Bump when the canonical text or section rules change: offsets and hashes from another version won't match.
PARSER_VERSION = 1

_BLOCK_TAGS = ("h2", "h3", "h4", "h5", "p", "li", "tr", "blockquote")
_HEADING_TAGS = ("h2", "h3", "h4", "h5")
_CONTAINER_TAGS = ("li", "p", "blockquote")  # table rows always join their cells, whatever they hold
# Layout elements end a run of loose text; inline markup (<span>, <strong>, <a>, <font>) does not.
_BREAK_TAGS = (
    *("div", "section", "article", "figure", "ul", "ol", "dl"),
    *("table", "thead", "tbody", "tfoot", "br", "hr"),
)
_SPACE = re.compile(r"\s+")
# Bidirectional controls and the byte-order mark carry no text; a zero-width space separates words.
_INVISIBLE = re.compile("[\u200e\u200f\u202a-\u202e\u2066-\u2069\ufeff]")
_NON_ID = re.compile(r"[^a-z0-9]+")
_YEAR = re.compile(r"(19|20)\d{2}")
# Older pages mark headings as a wholly bold paragraph, <p><strong>العلاج</strong></p>, rather than an <h2>.
_BOLD_TAGS = ("strong", "b")
_BOLD_HEADING_MAX_WORDS = 12
_CLAUSE_END = tuple(".:;؛،,!?؟")
# The reference list closes the article, after a line such as "المراجع", "المرجع", "المرجعان" or "References".
_REFERENCES = re.compile(r"^(?:ال)?(?:مراجع|مرجع(?:ان)?)$|^references?$", re.IGNORECASE)
_MARKER_NOISE = re.compile(r"[\s:\-–]")
_MIN_LATIN_LETTERS = 20  # a line with more Latin than Arabic letters, and at least this many, is a citation
_LINK_ONLY_MAX_WORDS = 12  # a longer paragraph that happens to be one link is still content


@dataclass(frozen=True)
class Section:
    index: int
    heading: str
    start: int  # offsets into Sheet.text: the section body, without its heading
    end: int
    lines: tuple[tuple[int, int], ...]  # (start, end) of each block line within the body


@dataclass
class Sheet:
    sheet_id: str
    url: str
    title: str
    published: str
    text: str
    sections: list[Section] = field(default_factory=list)
    coverage: float = 1.0  # share of the article's words that made it into `text`

    @property
    def url_en(self) -> str:
        return self.url.replace("/ar/news-room/", "/news-room/")

    @property
    def year(self) -> int | None:
        match = _YEAR.search(self.published)
        return int(match.group()) if match else None

    @property
    def text_sha256(self) -> str:
        return sha256(self.text)


def sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def sheet_id_from_url(url: str) -> str | None:
    """A stable ID from the URL's slug: ASCII, lowercase, words joined by "-".

    "influenza-(seasonal)" → "influenza-seasonal", "guillain-barr%C3%A9-syndrome" → "guillain-barre-syndrome".
    """
    match = DETAIL_PATH.match(unquote(urlsplit(url).path))
    if not match:
        return None
    ascii_slug = unicodedata.normalize("NFKD", match.group(1)).encode("ascii", "ignore").decode().lower()
    return _NON_ID.sub("-", ascii_slug).strip("-") or None


def canonical_url(href: str) -> str | None:
    """The absolute, percent-encoded URL of a fact-sheet link, or None for any other link."""
    path = unquote(urlsplit(urljoin(BASE_URL, href)).path).rstrip("/")
    if not DETAIL_PATH.match(path):
        return None
    return BASE_URL + quote(path, safe="/-()")


def discover(listing_html: str) -> list[str]:
    """Absolute URLs of every Arabic fact sheet on the listing page, sorted by sheet ID, without duplicates.

    Raises ValueError if two different slugs would get the same sheet ID.
    """
    soup = BeautifulSoup(listing_html, "lxml")
    by_id: dict[str, str] = {}
    for link in soup.find_all("a", href=True):
        url = canonical_url(str(link["href"]))
        sheet_id = sheet_id_from_url(url) if url else None
        if url is None or sheet_id is None:
            continue
        if by_id.setdefault(sheet_id, url) != url:
            raise ValueError(f"two fact sheets map to the ID {sheet_id!r}: {by_id[sheet_id]} and {url}")
    return [by_id[sheet_id] for sheet_id in sorted(by_id)]


def _clean(text: str) -> str:
    return _SPACE.sub(" ", _INVISIBLE.sub("", text.replace("\u200b", " "))).strip()


def _block_text(element: Tag) -> str:
    if element.name == "tr":
        cells = [_clean(cell.get_text(" ")) for cell in element.find_all(["th", "td"])]
        return " | ".join(cell for cell in cells if cell)
    text = _clean(element.get_text(" "))
    return f"- {text}" if element.name == "li" and text else text


def _containers(article: Tag) -> set[int]:
    """Blocks that hold a heading or several blocks: a list item made of sub-sections, or an unclosed <li>
    that swallowed the rest of the page. Their own text and each block inside them are separate lines, so a
    whole section never collapses into one line."""
    found = set()
    for element in article.find_all(_CONTAINER_TAGS):
        inner = element.find_all(_BLOCK_TAGS)
        if len(inner) >= 2 or any(block.name in _HEADING_TAGS for block in inner):
            found.add(id(element))
    return found


def _lines(article: Tag) -> list[tuple[Tag | None, str]]:
    """Every line of the article in document order, with its block element: None for text loose in a <div>
    and for a container's own text. A block is one line; loose text runs until the next block or break."""
    containers = _containers(article)
    lines: list[tuple[Tag | None, str]] = []
    run: list[str] = []

    def flush(owner: Tag | None) -> None:
        text = _clean(" ".join(run))
        run.clear()
        if text:
            lines.append((None, f"- {text}" if owner is not None and owner.name == "li" else text))

    def walk(node: Tag, owner: Tag | None) -> None:
        for child in node.children:
            if type(child) is NavigableString:  # not a comment, script or style
                run.append(str(child))
            elif isinstance(child, Tag):
                container = id(child) in containers
                if child.name in _BLOCK_TAGS and not container:
                    flush(owner)
                    lines.append((child, _block_text(child)))
                elif container or child.name in _BREAK_TAGS:
                    inner = child if container else owner
                    flush(owner)
                    walk(child, inner)
                    flush(inner)
                else:
                    walk(child, owner)  # inline markup: its text continues the current line

    walk(article, None)
    flush(None)
    return lines


def _wholly_inside(element: Tag, tags: tuple[str, ...]) -> bool:
    """True when every piece of the element's text sits inside one of `tags`."""
    for string in element.strings:
        if not _clean(str(string)):
            continue
        parents = []
        for parent in string.parents:
            if parent is element:
                break
            parents.append(parent.name)
        if not any(name in tags for name in parents):
            return False
    return True


def _is_bold_heading(element: Tag, text: str) -> bool:
    """A short paragraph, all of whose text is bold, that doesn't end like a sentence or a lead-in."""
    if element.name != "p" or len(text.split()) > _BOLD_HEADING_MAX_WORDS or text.endswith(_CLAUSE_END):
        return False
    return _wholly_inside(element, _BOLD_TAGS)


def _is_link_only(element: Tag, text: str) -> bool:
    """A short paragraph or list item that is nothing but links ("صحيفة وقائع عن السل"): navigation."""
    return (
        element.name in ("p", "li")
        and _count_words(text) <= _LINK_ONLY_MAX_WORDS
        and _wholly_inside(element, ("a",))
    )


def _is_references_marker(text: str) -> bool:
    return bool(_REFERENCES.match(_MARKER_NOISE.sub("", text)))


def _is_noise(text: str) -> bool:
    """A line with no letters or digits ("---"), or one written mostly in Latin script (a citation, an English
    title): the corpus is Arabic text."""
    if not any(ch.isalnum() for ch in text):
        return True
    latin = sum(1 for ch in text if ch.isascii() and ch.isalpha())
    arabic = sum(1 for ch in text if "\u0600" <= ch <= "\u06ff")
    return latin >= _MIN_LATIN_LETTERS and latin > arabic


def parse(html: str, url: str) -> Sheet:
    """Turn a fact-sheet page into a `Sheet`.

    Canonical text: each section is its heading line followed by its lines, sections separated by a blank
    line. A line is a block (paragraph, list item, table row, sub-heading) or a run of text loose in a <div>.
    A section starts at an <h2> (an <h3> on pages with no <h2>) or at a wholly bold short paragraph (the older
    page template). Text before the first heading forms a section headed by the title. Empty headings are
    ignored, list items start with "- " and table rows join their cells with " | ".

    Not part of the text: the reference list (from a line such as "المراجع" to the end of the article), lines
    written mostly in Latin script (citations), short link-only lines ("see also" navigation) and lines with
    no letters or digits ("---").
    """
    sheet_id = sheet_id_from_url(url)
    if sheet_id is None:
        raise ValueError(f"not a WHO Arabic fact-sheet URL: {url}")
    soup = BeautifulSoup(html, "lxml")
    title_tag = soup.find("h1")
    title = _clean(title_tag.get_text(" ")) if title_tag else ""
    stamp = title_tag.find_next("span", class_="timestamp") if title_tag else None
    published = _clean(stamp.get_text(" ")) if stamp else ""
    article = soup.select_one("article.sf-detail-body-wrapper")
    if article is None:
        raise ValueError(f"no article body found: {url}")

    # Sections start at <h2>; a page with no <h2> uses its <h3>s instead.
    section_tags = ("h2",) if any(_clean(h.get_text(" ")) for h in article.find_all("h2")) else ("h3",)
    raw_sections: list[tuple[str, list[str]]] = [(title, [])]
    lines = _lines(article)
    dropped_words = 0  # left out on purpose, so they don't count against coverage
    for i, (element, text) in enumerate(lines):
        if _is_references_marker(text):
            dropped_words += sum(_count_words(rest) for _, rest in lines[i:])
            break
        if _is_noise(text) or (element is not None and _is_link_only(element, text)):
            dropped_words += _count_words(text)
            continue
        if element is not None and (element.name in section_tags or _is_bold_heading(element, text)):
            raw_sections.append((text, []))
        else:
            raw_sections[-1][1].append(text)

    parts: list[str] = []
    sections: list[Section] = []
    offset = 0
    for heading, lines in raw_sections:
        if not lines:
            continue  # a heading with no body, or no text before the first heading
        if parts:
            parts.append("\n\n")
            offset += 2
        parts.append(heading + "\n")
        offset += len(heading) + 1
        body_start = offset
        spans = []
        for i, line in enumerate(lines):
            if i:
                parts.append("\n")
                offset += 1
            spans.append((offset, offset + len(line)))
            parts.append(line)
            offset += len(line)
        sections.append(Section(len(sections), heading, body_start, offset, tuple(spans)))

    text = "".join(parts)
    article_words = _count_words(article.get_text(" ")) - dropped_words
    coverage = _count_words(text) / article_words if article_words > 0 else 0.0
    return Sheet(sheet_id, url, title, published, text, sections, coverage)


def _count_words(text: str) -> int:
    """Whitespace tokens with at least one letter or digit, so "-" and "|" markers don't count."""
    return sum(1 for token in text.split() if any(ch.isalnum() for ch in token))
