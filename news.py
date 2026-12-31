"""Fetch and cache one day's news across sports, entertainment, and current_affairs."""

from __future__ import annotations

import html
import json
import re
import urllib.parse
import xml.etree.ElementTree as ET
from datetime import date, timedelta
from email.utils import parsedate_to_datetime
from pathlib import Path
from typing import Literal

import httpx
from bs4 import BeautifulSoup
from googlenewsdecoder import gnewsdecoder

Topic = Literal["sports", "entertainment", "current_affairs"]

CATEGORY_QUERIES: dict[Topic, str] = {
    "sports": "(cricket OR football OR tennis OR NBA OR Olympics)",
    "entertainment": "(movie OR film OR album OR music OR actor OR Netflix)",
    "current_affairs": "(economy OR government OR AI OR tech OR business OR summit)",
}

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
    )
}


def _clean_text(raw: str) -> str:
    text = html.unescape(raw or "")
    text = re.sub(r"<[^>]+>", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def _extract_article_body(url: str, client: httpx.Client) -> tuple[str, str]:
    """Decode Google News redirect (if needed) and extract leading article paragraphs."""
    resolved_url = url
    if "news.google.com" in url:
        try:
            decoded = gnewsdecoder(url, interval=0.2)
            if (decoded.get("success") or decoded.get("status")) and decoded.get("decoded_url"):
                resolved_url = decoded["decoded_url"]
        except Exception:
            pass

    try:
        resp = client.get(resolved_url, follow_redirects=True, timeout=8.0)
        if resp.status_code == 200 and "text/html" in resp.headers.get("content-type", ""):
            soup = BeautifulSoup(resp.text, "html.parser")
            paras = [
                _clean_text(p.get_text(" ", strip=True))
                for p in soup.find_all("p")
            ]
            good_paras = [p for p in paras if len(p) >= 50]
            if good_paras:
                return resolved_url, " ".join(good_paras[:6])[:1600]
    except Exception:
        pass
    return resolved_url, ""


def _fetch_rss(query: str, target_date: str, limit: int = 6) -> list[dict]:
    d = date.fromisoformat(target_date)
    after_d = (d - timedelta(days=1)).isoformat()
    before_d = (d + timedelta(days=1)).isoformat()
    full_q = f"{query} after:{after_d} before:{before_d}"
    rss_url = (
        "https://news.google.com/rss/search?"
        + urllib.parse.urlencode({"q": full_q, "hl": "en-US", "gl": "US", "ceid": "US:en"})
    )

    with httpx.Client(headers=HEADERS, timeout=15.0) as client:
        resp = client.get(rss_url)
        resp.raise_for_status()
        root = ET.fromstring(resp.content)

        articles: list[dict] = []
        seen_titles: set[str] = set()

        for item in root.findall("./channel/item"):
            title = _clean_text(item.findtext("title") or "")
            link = (item.findtext("link") or "").strip()
            pub_raw = (item.findtext("pubDate") or "").strip()
            if not title or not link.startswith("http"):
                continue

            if pub_raw:
                try:
                    pub_dt = parsedate_to_datetime(pub_raw).date()
                    if abs((pub_dt - d).days) > 1:
                        continue
                except Exception:
                    pass

            key = title.lower()
            if key in seen_titles:
                continue
            seen_titles.add(key)

            final_url, body = _extract_article_body(link, client)
            if not body:
                # Keep headline-only fallback if publisher blocks scraping
                body = title

            articles.append(
                {
                    "title": title,
                    "body": body,
                    "url": final_url,
                    "published_date": target_date,
                }
            )
            if len(articles) >= limit:
                break

    return articles


def get_news_for_date(
    news_date: str,
    cache_dir: Path | str = "data/news_cache",
    per_topic: int = 5,
    force_refresh: bool = False,
) -> dict[Topic, list[dict]]:
    """Return cached or freshly fetched articles for `news_date` grouped by topic."""
    cache_path = Path(cache_dir) / f"{news_date}.json"
    if cache_path.exists() and not force_refresh:
        return json.loads(cache_path.read_text(encoding="utf-8"))

    digest: dict[Topic, list[dict]] = {}
    for topic, query in CATEGORY_QUERIES.items():
        items = _fetch_rss(query, news_date, limit=per_topic)
        for item in items:
            item["topic"] = topic
        digest[topic] = items

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache_path.write_text(json.dumps(digest, indent=2, ensure_ascii=False), encoding="utf-8")
    return digest


if __name__ == "__main__":
    yesterday = (date.today() - timedelta(days=1)).isoformat()
    data = get_news_for_date(yesterday, force_refresh=True)
    for topic, items in data.items():
        rich = sum(1 for a in items if len(a["body"]) > len(a["title"]) + 40)
        print(f"{topic}: {len(items)} articles ({rich} with full body)")
        if items:
            print(f"  sample: {items[0]['title'][:70]} | body_len={len(items[0]['body'])} | {items[0]['url'][:60]}")
