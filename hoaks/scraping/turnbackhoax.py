"""Scraper for TurnBackHoax.id (Mafindo) — the HOAKS-labelled half of the data.

The site was rebuilt and the WordPress REST API is gone: /wp-json/wp/v2/posts
answered 404 when this was last checked (2026-12-08), and ?rest_route= just
serves the homepage. Articles now live at /articles/<id>-<slug>, and the archive
paginates through /articles?page=N at 10 articles per page.

Every article embeds a schema.org ClaimReview block, which beats regex over the
body as a primary source. It carries the reviewed claim, the verdict on a 1-5
scale, the platform the hoax appeared on, and the publication date — and the
date matters, because the RSS feed drops pubDate entirely and the temporal
evaluation split is useless without it.

IMPORTANT — the `text` field holds the NARASI (the hoax claim itself), not the
penjelasan (the rebuttal). Training on rebuttal text teaches the model to
recognise Mafindo's house style instead of hoaxes. ClaimReview.claimReviewed
only repeats the headline, so the narasi still has to come out of the body.
"""
from __future__ import annotations

import json
import re

from bs4 import BeautifulSoup

from hoaks.config import HOAX_SOURCE, LABEL_HOAKS, LABEL_VALID
from hoaks.scraping.base import PoliteSession

BASE = "https://turnbackhoax.id"
ARCHIVE = f"{BASE}/articles"

# Labels in the title that we treat as "hoaks" for the binary task.
_HOAX_TAGS = re.compile(r"\[(salah|hoaks|hoax|penipuan|disinformasi|fitnah)\]", re.I)
# Titles Mafindo marks as true or as satire are not hoaxes.
_VALID_TAGS = re.compile(r"\[(benar|fakta)\]", re.I)
_ARTICLE_HREF = re.compile(r"/articles/\d+-")

# Articles delimit their sections with a bare <strong>Narasi</strong>,
# <strong>Penjelasan</strong> and so on. Matching those elements is what keeps
# the rebuttal out of `text`; see the module docstring for why that matters.
_SECTION = re.compile(r"^\s*(narasi|penjelasan|kesimpulan|referensi)\s*:?\s*$", re.I)
# Heading that starts the "related articles" block at the end of the page.
_TAIL_HEADING = "artikel terbaru"
# Fallback for pages without the <strong> markers. Note the optional colon:
# requiring "Penjelasan:" lets the match run to the end of the article, which
# is how the rebuttal used to end up in the training text.
_NARASI = re.compile(
    r"Narasi\s*:?\s*(.+?)(?:Penjelasan\s*:?|Kesimpulan\s*:?|Referensi\s*:?|$)", re.I | re.S
)

# ClaimReview verdicts, lowercased, that mean the claim is false. The site
# mixes Indonesian and English spellings, and ratingValue is a constant "1" on
# every article regardless of verdict, so alternateName is the only usable
# signal. "Dalam Proses" means Mafindo has not finished reviewing; those fall
# through to the bracket tag in the title, which is Mafindo's own assertion.
_HOAX_VERDICTS = {
    "salah", "hoaks", "hoax", "penipuan", "disinformasi", "fitnah", "menyesatkan",
    "false", "misleading", "scam",
}
_VALID_VERDICTS = {"benar", "fakta", "true"}


def iter_article_urls(session: PoliteSession, max_pages: int) -> list[str]:
    """Collect article URLs from the paginated archive, oldest page last.

    Stops early when a page yields no new URL, which is how the archive signals
    that it has run out (it serves 200 rather than 404 past the end).
    """
    seen: list[str] = []
    known: set[str] = set()
    for page in range(1, max_pages + 1):
        try:
            resp = session.get(ARCHIVE, params={"page": page})
        except RuntimeError as exc:
            print(f"[turnbackhoax] halaman {page} gagal, berhenti: {exc}")
            break
        soup = BeautifulSoup(resp.content, "lxml")
        fresh = []
        for a in soup.find_all("a", href=True):
            href = a["href"]
            if not _ARTICLE_HREF.search(href):
                continue
            url = href if href.startswith("http") else BASE + href
            if url not in known:
                known.add(url)
                fresh.append(url)
        if not fresh:
            print(f"[turnbackhoax] halaman {page} tak membawa URL baru, berhenti.")
            break
        seen.extend(fresh)
    return seen


def _claim_review(soup: BeautifulSoup) -> dict:
    """Return the ClaimReview node, or {} when the page has none."""
    for tag in soup.find_all("script", type="application/ld+json"):
        if not tag.string:
            continue
        try:
            data = json.loads(tag.string)
        except json.JSONDecodeError:
            continue
        for node in data if isinstance(data, list) else [data]:
            if isinstance(node, dict) and node.get("@type") == "ClaimReview":
                return node
    return {}


def _label_from(verdict: str, title: str) -> int | None:
    """Map a verdict to our binary label. None means "do not use this row".

    The ClaimReview rating is the primary signal because it is what Mafindo
    actually asserts; the bracket tag in the title is the fallback. Anything we
    cannot place confidently is dropped rather than guessed at.
    """
    v = verdict.strip().lower()
    if v in _HOAX_VERDICTS:
        return LABEL_HOAKS
    if v in _VALID_VERDICTS:
        return LABEL_VALID
    if _HOAX_TAGS.search(title):
        return LABEL_HOAKS
    if _VALID_TAGS.search(title):
        return LABEL_VALID
    return None


def parse_article(session: PoliteSession, url: str) -> dict | None:
    """Fetch one article and map it to our schema, or None if unusable."""
    try:
        resp = session.get(url)
    except RuntimeError as exc:
        print(f"[turnbackhoax] lewati {url}: {exc}")
        return None

    soup = BeautifulSoup(resp.content, "lxml")
    review = _claim_review(soup)
    item = review.get("itemReviewed") or {}
    rating = review.get("reviewRating") or {}

    title = _html_to_text(review.get("claimReviewed") or "")
    if not title:
        heading = soup.find(["h1", "h2"])
        title = heading.get_text(" ", strip=True) if heading else ""

    verdict = str(rating.get("alternateName") or "")
    label = _label_from(verdict, title)
    if label is None:
        return None

    narasi = _extract_narasi(soup)
    if not narasi:
        return None

    appearance = item.get("appearance") or {}
    return {
        "text": narasi,
        "label": label,
        "source": HOAX_SOURCE,
        "published_date": (item.get("datePublished") or "")[:10],
        "url": review.get("url") or url,
        "title": title,
        # Kept for analysis, dropped by build_dataset.py's column selection.
        "verdict": verdict,
        "rating_value": rating.get("ratingValue"),
        "platform": appearance.get("url"),
    }


def _extract_narasi(soup: BeautifulSoup) -> str:
    """Pull the Narasi section only, walking the article in document order.

    Flattening the page first and splitting on "Penjelasan" with a regex pulled
    in the whole rebuttal, roughly five times the claim's length, because the
    marker carries no colon. Reading the <strong> delimiters off the tree
    instead keeps the claim clean. Falls back to the regex when a page has no
    markers at all.
    """
    article = soup.find("article")
    if article is not None:
        parts: list[str] = []
        section: str | None = None
        for node in article.descendants:
            name = getattr(node, "name", None)
            if name == "strong":
                marker = _SECTION.match(node.get_text(" ", strip=True))
                if marker:
                    section = marker.group(1).lower()
                    continue
            if name in ("h2", "h3") and _TAIL_HEADING in node.get_text(strip=True).lower():
                break  # related-articles block, not part of this article
            if section == "narasi" and isinstance(node, str):
                chunk = node.strip()
                if chunk and not _SECTION.match(chunk):
                    parts.append(chunk)
        narasi = re.sub(r"\s+", " ", " ".join(parts)).strip()
        if narasi:
            return narasi

    m = _NARASI.search(soup.get_text(" ", strip=True))
    return (m.group(1) if m else "").strip()


def _html_to_text(html: str) -> str:
    return BeautifulSoup(html, "lxml").get_text(" ", strip=True)


def scrape(max_pages: int = 40, per_page: int | None = None) -> list[dict]:
    """Crawl the archive and return labelled rows.

    max_pages counts archive pages, and the site serves 10 articles per page,
    so this fetches up to max_pages * 10 articles plus max_pages listing
    requests. `per_page` is accepted and ignored: the old WP API let us ask for
    50 at a time, the current site does not.
    """
    session = PoliteSession()
    urls = iter_article_urls(session, max_pages)
    print(f"[turnbackhoax] {len(urls)} URL artikel terkumpul, mulai mengambil isinya.")

    rows: list[dict] = []
    for i, url in enumerate(urls, 1):
        row = parse_article(session, url)
        if row:
            rows.append(row)
        if i % 25 == 0:
            print(f"[turnbackhoax] {i}/{len(urls)} artikel, {len(rows)} baris terpakai.")
    print(f"[turnbackhoax] selesai: {len(rows)} baris dari {len(urls)} artikel.")
    return rows
