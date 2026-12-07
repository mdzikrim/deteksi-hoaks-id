"""Scraper for mainstream outlets — the VALID-labelled half of the data.

We pull article URLs from each outlet's RSS feed, then extract clean body text
with trafilatura (handles boilerplate removal well across sites). Using >=3
outlets is what makes the cross-source evaluation split possible, so keep the
`source` tag accurate.

TODO(verify): RSS URLs drift over time — confirm each feed still resolves.
Consider category-specific feeds so the topic mix roughly matches the hoax set
(politics, health, disaster) and doesn't hand the model an easy topic shortcut.
"""
from __future__ import annotations

import trafilatura

from hoaks.config import LABEL_VALID
from hoaks.scraping.base import PoliteSession

# source_tag -> RSS feed. Verify/extend these before crawling.
FEEDS = {
    "cnn": "https://www.cnnindonesia.com/nasional/rss",
    "kompas": "https://www.kompas.com/rss",
    "detik": "https://rss.detik.com/index.php/detiknews",
    "tempo": "https://rss.tempo.co/nasional",
}


def _feed_links(session: PoliteSession, feed_url: str) -> list[str]:
    xml = session.get(feed_url).text
    # crude but dependency-free RSS link extraction
    import re

    return re.findall(r"<link>(https?://[^<]+)</link>", xml)


def scrape_source(source: str, limit: int = 300) -> list[dict]:
    """Fetch up to `limit` articles from one outlet's feed."""
    if source not in FEEDS:
        raise ValueError(f"Unknown source '{source}'. Known: {list(FEEDS)}")
    session = PoliteSession()
    rows: list[dict] = []
    for url in _feed_links(session, FEEDS[source])[:limit]:
        html = session.get(url).text
        body = trafilatura.extract(html, include_comments=False)
        if not body:
            continue
        meta = trafilatura.extract_metadata(html)
        rows.append(
            {
                "text": body,
                "label": LABEL_VALID,
                "source": source,
                "published_date": (meta.date if meta and meta.date else ""),
                "url": url,
                "title": (meta.title if meta else ""),
            }
        )
    return rows


def scrape(sources: list[str] | None = None, limit: int = 300) -> list[dict]:
    rows: list[dict] = []
    for src in sources or list(FEEDS):
        rows.extend(scrape_source(src, limit))
    return rows
