"""Public project pages. Fetch via the same bounded downloader as paper pages."""

from html.parser import HTMLParser
from urllib.parse import parse_qs, urlencode, urljoin, urlsplit

from module_agent.code.adapters.pdf_repository import download_text
from module_agent.code.domain.github_links import public_link


class Page(HTMLParser):
    def __init__(self, url: str):
        super().__init__()
        self.url = url
        self.links: list[str] = []
        self.results: list[str] = []
        self.parts: list[str] = []
        self.hidden = 0

    def handle_starttag(self, tag, attrs):
        if tag in ("script", "style", "noscript"):
            self.hidden += 1
        if self.hidden or tag != "a":
            return
        fields = dict(attrs)
        try:
            href = urljoin(self.url, fields.get("href") or "")
            link = urlsplit(href)
            if link.hostname in (
                "duckduckgo.com",
                "html.duckduckgo.com",
            ) and link.path.startswith("/l/"):
                href = parse_qs(link.query).get("uddg", [""])[0]
        except ValueError:
            return
        if valid := public_link(href):
            self.links.append(valid)
            if "result__a" in (fields.get("class") or "").split():
                self.results.append(valid)

    def handle_endtag(self, tag):
        if tag in ("script", "style", "noscript"):
            self.hidden = max(0, self.hidden - 1)

    def handle_data(self, data):
        if not self.hidden:
            self.parts.append(data)

    @property
    def text(self):
        return " ".join(" ".join(self.parts).split())


async def read_page(url: str) -> Page:
    if not public_link(url):
        raise ValueError("Expected public HTTPS page")
    page = Page(url)
    page.feed(
        await download_text(
            url, max_bytes=1024 * 1024, timeout_seconds=7, allow_redirects=False
        )
    )
    page.close()
    return page


async def search_web(query: str) -> list[str]:
    page = await read_page(
        "https://html.duckduckgo.com/html/?" + urlencode({"q": query})
    )
    if not page.results and "no results" not in page.text.casefold():
        raise ValueError("Web search unavailable or unrecognized response")
    return list(dict.fromkeys(page.results))[:6]
