"""Polite HTTP session shared by all scrapers.

Rules we follow: identify ourselves, rate-limit, retry with backoff. Always
check a site's robots.txt and terms before scraping at scale.
"""
from __future__ import annotations

import os
import time

import requests

# Identify the client without shipping a placeholder address to other people's
# servers. Set SCRAPER_CONTACT if you want a real contact line in the header.
_CONTACT = os.getenv("SCRAPER_CONTACT", "").strip()
USER_AGENT = "DeteksiHoaksBot/0.1 (research project)" + (f" contact: {_CONTACT}" if _CONTACT else "")


class PoliteSession:
    def __init__(self, delay: float = 1.5, max_retries: int = 3, timeout: int = 20):
        self.delay = delay
        self.max_retries = max_retries
        self.timeout = timeout
        self._s = requests.Session()
        self._s.headers.update({"User-Agent": USER_AGENT})

    def get(self, url: str, **kwargs) -> requests.Response:
        last_exc: Exception | None = None
        for attempt in range(self.max_retries):
            try:
                resp = self._s.get(url, timeout=self.timeout, **kwargs)
                resp.raise_for_status()
                time.sleep(self.delay)  # be nice to the server
                return resp
            except requests.RequestException as exc:
                last_exc = exc
                time.sleep(self.delay * (2**attempt))  # exponential backoff
        raise RuntimeError(f"GET failed after {self.max_retries} tries: {url}") from last_exc
