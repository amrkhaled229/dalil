"""A polite fetcher with a local cache: it obeys robots.txt, waits between requests and fetches a page once.

Raw pages are cached under `data/raw/` (gitignored), because source text is not ours to publish. Each page
gets a sidecar `.json` with its URL, status, fetch time and SHA-256, so a build can say exactly what it saw.
"""

from __future__ import annotations

import hashlib
import json
import logging
import time
import urllib.robotparser
from collections.abc import Callable
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from urllib.parse import urlsplit

import httpx

from dalil import __version__

log = logging.getLogger(__name__)

USER_AGENT_NAME = "DalilResearchFetcher"
RETRY_STATUSES = {429, 500, 502, 503, 504}


def user_agent(contact: str | None = None) -> str:
    """A descriptive User-Agent; the contact is added only when the operator sets one."""
    details = "non-commercial research" + (f"; contact: {contact}" if contact else "")
    return f"{USER_AGENT_NAME}/{__version__} ({details})"


class RobotsDisallowed(Exception):
    """robots.txt forbids fetching this URL."""


class FetchError(Exception):
    """The page could not be fetched (after retries, or with a non-retryable status)."""


@dataclass(frozen=True)
class PageMeta:
    url: str
    final_url: str
    status: int
    content_type: str
    fetched_at: str
    sha256: str


class RawCache:
    """Pages stored as `<key>.html` with a `<key>.json` sidecar of `PageMeta`."""

    def __init__(self, root: Path) -> None:
        self.root = root

    def html_path(self, key: str) -> Path:
        return self.root / f"{key}.html"

    def meta_path(self, key: str) -> Path:
        return self.root / f"{key}.json"

    def has(self, key: str) -> bool:
        return self.html_path(key).exists() and self.meta_path(key).exists()

    def entries(self) -> list[str]:
        return sorted(p.stem for p in self.root.glob("*.html") if self.meta_path(p.stem).exists())

    def read(self, key: str) -> tuple[str, PageMeta]:
        html = self.html_path(key).read_text(encoding="utf-8")
        meta = PageMeta(**json.loads(self.meta_path(key).read_text(encoding="utf-8")))
        return html, meta

    def write(self, key: str, html: str, meta: PageMeta) -> None:
        self.root.mkdir(parents=True, exist_ok=True)
        self.html_path(key).write_text(html, encoding="utf-8")
        self.meta_path(key).write_text(
            json.dumps(asdict(meta), ensure_ascii=False, indent=2), encoding="utf-8"
        )


class PoliteFetcher:
    """Fetches pages from one site, at most one request every `delay` seconds, only where robots.txt allows.

    `sleep` and `clock` are injectable so tests run instantly.
    """

    def __init__(
        self,
        client: httpx.Client,
        *,
        delay: float = 5.0,
        max_retries: int = 3,
        sleep: Callable[[float], None] = time.sleep,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.client = client
        self.delay = delay
        self.max_retries = max_retries
        self.sleep = sleep
        self.clock = clock
        self._last_request: float | None = None
        self._robots: dict[str, urllib.robotparser.RobotFileParser] = {}

    def _wait_turn(self) -> None:
        if self._last_request is not None:
            remaining = self.delay - (self.clock() - self._last_request)
            if remaining > 0:
                self.sleep(remaining)
        self._last_request = self.clock()

    def _robots_for(self, url: str) -> urllib.robotparser.RobotFileParser:
        parts = urlsplit(url)
        origin = f"{parts.scheme}://{parts.netloc}"
        if origin not in self._robots:
            parser = urllib.robotparser.RobotFileParser(f"{origin}/robots.txt")
            self._wait_turn()
            response = self.client.get(f"{origin}/robots.txt")
            if response.status_code == 200:
                parser.parse(response.text.splitlines())
            elif response.status_code in (401, 403) or response.status_code >= 500:
                # RFC 9309: unreachable or forbidden robots.txt means "assume everything is disallowed".
                parser.disallow_all = True
            else:
                parser.allow_all = True  # no robots.txt (4xx): everything is allowed
            self._robots[origin] = parser
        return self._robots[origin]

    def allowed(self, url: str) -> bool:
        agent = str(self.client.headers.get("user-agent", USER_AGENT_NAME))
        return self._robots_for(url).can_fetch(agent, url)

    def get(self, url: str) -> tuple[str, PageMeta]:
        """Fetch one page, waiting its turn and retrying transient errors with backoff."""
        if not self.allowed(url):
            raise RobotsDisallowed(url)
        for attempt in range(self.max_retries + 1):
            self._wait_turn()
            try:
                response = self.client.get(url)
            except httpx.TransportError as error:
                if attempt == self.max_retries:
                    raise FetchError(f"{url}: {error}") from error
                self.sleep(self.delay * 2**attempt)
                continue
            if response.status_code in RETRY_STATUSES and attempt < self.max_retries:
                retry_after = response.headers.get("retry-after", "")
                wait = float(retry_after) if retry_after.isdigit() else self.delay * 2**attempt
                log.warning("%s returned %s; retrying in %.0f s", url, response.status_code, wait)
                self.sleep(wait)
                continue
            if response.status_code != 200:
                raise FetchError(f"{url}: HTTP {response.status_code}")
            html = response.text
            meta = PageMeta(
                url=url,
                final_url=str(response.url),
                status=response.status_code,
                content_type=response.headers.get("content-type", ""),
                fetched_at=datetime.now(UTC).isoformat(timespec="seconds"),
                sha256=hashlib.sha256(html.encode("utf-8")).hexdigest(),
            )
            return html, meta
        raise FetchError(f"{url}: gave up after {self.max_retries} retries")  # pragma: no cover


def make_client(contact: str | None = None, transport: httpx.BaseTransport | None = None) -> httpx.Client:
    return httpx.Client(
        headers={"user-agent": user_agent(contact), "accept-language": "ar"},
        timeout=httpx.Timeout(30.0),
        follow_redirects=True,
        transport=transport,
    )
