"""Scraper for TurnBackHoax.id (Mafindo) — the HOAKS-labelled half of the data.

TurnBackHoax runs on WordPress, so the cleanest, most stable entry point is the
WordPress REST API rather than parsing HTML. Each post's title carries a bracket
label like [SALAH], [HOAKS], [PENIPUAN]; the body typically contains a
"Narasi:" block with the original hoax claim followed by a "Penjelasan:" section
with the fact-check.

IMPORTANT — extract the NARASI (the hoax claim itself), not the penjelasan
(the rebuttal). Training on the rebuttal text teaches the model to recognise
Mafindo's writing style instead of hoaxes.

TODO(verify): confirm the /wp-json/ endpoint is enabled and that the
"Narasi"/"Penjelasan" markers still match the current post format before a full
crawl. Selectors below are a reasonable starting point, not verified today.
"""
from __future__ import annotations

import re

from bs4 import BeautifulSoup

from hoaks.config import HOAX_SOURCE, LABEL_HOAKS
from hoaks.scraping.base import PoliteSession

WP_API = "https://turnbackhoax.id/wp-json/wp/v2/posts"

# Labels in the title that we treat as "hoaks" for the binary task.
_HOAX_TAGS = re.compile(r"\[(salah|hoaks|hoax|penipuan|disinformasi|fitnah)\]", re.I)
_NARASI = re.compile(r"Narasi\s*:?\s*(.+?)(?:Penjelasan\s*:|Referensi\s*:|$)", re.I | re.S)


def fetch_page(session: PoliteSession, page: int, per_page: int = 50) -> list[dict]:
    """Fetch one page of posts from the WP REST API and map to our schema."""
    resp = session.get(WP_API, params={"per_page": per_page, "page": page})
    rows: list[dict] = []
    for post in resp.json():
        title = _html_to_text(post["title"]["rendered"])
        if not _HOAX_TAGS.search(title):
            continue  # skip non-labelled posts
        narasi = _extract_narasi(post["content"]["rendered"])
        if not narasi:
            continue
        rows.append(
            {
                "text": narasi,
                "label": LABEL_HOAKS,
                "source": HOAX_SOURCE,
                "published_date": post["date"][:10],
                "url": post["link"],
                "title": title,
            }
        )
    return rows


def _extract_narasi(html: str) -> str:
    text = _html_to_text(html)
    m = _NARASI.search(text)
    return (m.group(1) if m else "").strip()


def _html_to_text(html: str) -> str:
    return BeautifulSoup(html, "lxml").get_text(" ", strip=True)


def scrape(max_pages: int = 40, per_page: int = 50) -> list[dict]:
    """Crawl up to max_pages of labelled hoax posts. Stops when a page is empty."""
    session = PoliteSession()
    rows: list[dict] = []
    for page in range(1, max_pages + 1):
        try:
            page_rows = fetch_page(session, page, per_page)
        except RuntimeError:
            break  # WP returns an error past the last page
        if not page_rows:
            break
        rows.extend(page_rows)
    return rows
