"""Scraper for mainstream outlets — the VALID-labelled half of the data.

We pull article URLs from each outlet's RSS feed, then extract clean body text
with trafilatura (handles boilerplate removal well across sites). Using >=3
outlets is what makes the cross-source evaluation split possible, so keep the
`source` tag accurate.

Which outlets we may use is a consent question, not just a technical one. Two
of the original four are gone and two more asked not to be used for training:

- kompas: every RSS path now 404s and the feed API answers 403. Dropped.
- detik: rss.detik.com no longer resolves; the feed moved to news.detik.com.
- tempo: robots.txt publishes `content-signal: ai-train=no` and blocks GPTBot,
  CCBot, ClaudeBot and the rest by name. Training on it is the thing it asks
  us not to do, so it is out even though a plain fetch is allowed.
- republika: no content-signal, but blocks 7 of 9 major AI crawlers by name.
  Treated as the same answer.

That leaves cnn, detik and antara, which clears the three-outlet minimum the
cross-source split needs. Re-check robots.txt before adding any outlet.

TODO(verify): consider category-specific feeds so the topic mix roughly
matches the hoax set (politics, health, disaster) and doesn't hand the model an
easy topic shortcut.
"""
from __future__ import annotations

import re
from xml.etree import ElementTree

import trafilatura

from hoaks.config import LABEL_VALID
from hoaks.scraping.base import PoliteSession

# source_tag -> RSS feed. Verified live 2026-12-08. Check robots.txt, and any
# content-signal in it, before adding an outlet here.
FEEDS = {
    "cnn": "https://www.cnnindonesia.com/nasional/rss",
    "detik": "https://news.detik.com/rss",
    "antara": "https://www.antaranews.com/rss/terkini.xml",
}


def _feed_links(session: PoliteSession, feed_url: str) -> list[str]:
    """Article URLs from an RSS feed, in feed order.

    Reads <link> per <item> rather than scanning the whole document: the
    channel carries its own <link> to the section front page, and a regex over
    the file picks that up as if it were an article.
    """
    xml = session.get(feed_url).content
    try:
        root = ElementTree.fromstring(xml)
    except ElementTree.ParseError:
        # Malformed feed: fall back to a scan, minus the channel-level links.
        found = re.findall(r"<item\b.*?</item>", xml.decode("utf-8", "replace"), re.S)
        return [m for item in found for m in re.findall(r"<link>\s*(https?://[^<\s]+)", item)]

    links: list[str] = []
    for item in root.iter("item"):
        node = item.find("link")
        url = (node.text or "").strip() if node is not None else ""
        if url.startswith("http"):
            links.append(url)
    return links


# Keep valid text the same length as a hoax claim. Measured on 999 scraped
# TurnBackHoax rows against 15 full articles: claims ran 14-282 words (median
# 70), article bodies 289-650 (median 476). The ranges barely touch, so a
# single word-count threshold at 273 told the classes apart with 99.9%
# accuracy. Train on that and the model learns "long means true" and nothing
# about deception, while the random split happily reports ~99%.
#
# Taking the lede fixes the length and keeps the register: the opening of a
# news report is a short factual assertion, which is the closest thing a real
# article has to a claim.
LEDE_MAX_WORDS = 80

_SENTENCE_END = re.compile(r"(?<=[.!?])\s+")


def _lede(body: str, max_words: int = LEDE_MAX_WORDS) -> str:
    """First whole sentences of `body`, up to max_words.

    Cuts on sentence boundaries so the text stays grammatical. A first
    sentence longer than the budget is kept whole rather than chopped
    mid-clause, which is why a few rows run slightly over.
    """
    out: list[str] = []
    used = 0
    for sentence in _SENTENCE_END.split(body.strip()):
        words = len(sentence.split())
        if out and used + words > max_words:
            break
        out.append(sentence)
        used += words
    return " ".join(out).strip()


def scrape_source(source: str, limit: int = 300) -> list[dict]:
    """Fetch up to `limit` articles from one outlet's feed."""
    if source not in FEEDS:
        raise ValueError(f"Unknown source '{source}'. Known: {list(FEEDS)}")
    session = PoliteSession()
    rows: list[dict] = []
    for url in _feed_links(session, FEEDS[source])[:limit]:
        try:
            html = session.get(url).text
        except RuntimeError as exc:
            print(f"[{source}] lewati {url}: {exc}")
            continue
        body = trafilatura.extract(html, include_comments=False)
        if not body:
            continue
        lede = _lede(body)
        if len(lede.split()) < 5:
            continue
        meta = trafilatura.extract_metadata(html)
        rows.append(
            {
                "text": lede,
                "label": LABEL_VALID,
                "source": source,
                "published_date": (meta.date if meta and meta.date else ""),
                "url": url,
                "title": (meta.title if meta else ""),
                # Kept for analysis; build_dataset.py drops it.
                "body_words": len(body.split()),
            }
        )
    return rows


def scrape(sources: list[str] | None = None, limit: int = 300) -> list[dict]:
    rows: list[dict] = []
    for src in sources or list(FEEDS):
        rows.extend(scrape_source(src, limit))
    return rows
