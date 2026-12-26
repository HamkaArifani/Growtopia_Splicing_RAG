from __future__ import annotations

import argparse
import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from src.config import RAW_DIR, settings

API_URL = settings.wiki_api_url
USER_AGENT = settings.wiki_user_agent
REQUEST_DELAY_SEC = settings.wiki_request_delay_sec
DEFAULT_CATEGORY = "Splicable"
MAX_TITLES_PER_REQUEST = 50  


class WikiScraperError(RuntimeError):
    """Raised when the MediaWiki API returns an error or malformed payload."""


class WikiScraper:
    """Minimal MediaWiki API client for category members and page wikitext."""

    def __init__(
        self,
        api_url: str = API_URL,
        user_agent: str = USER_AGENT,
        request_delay_sec: float = REQUEST_DELAY_SEC,
        timeout_sec: float = 30.0,
    ) -> None:
        self.api_url = api_url
        self.request_delay_sec = request_delay_sec
        self.timeout_sec = timeout_sec

        self.session = requests.Session()
        self.session.headers.update({"User-Agent": user_agent})
        retry = Retry(
            total=3,
            backoff_factor=1.0,
            status_forcelist=(429, 500, 502, 503, 504),
            allowed_methods=("GET",),
        )
        self.session.mount("https://", HTTPAdapter(max_retries=retry))
        self.session.mount("http://", HTTPAdapter(max_retries=retry))

    def _get(self, params: dict[str, Any]) -> dict[str, Any]:
        """Perform a rate-limited API GET and return the decoded JSON body."""
        query = {**params, "format": "json", "formatversion": 2}
        try:
            response = self.session.get(
                self.api_url, params=query, timeout=self.timeout_sec
            )
            response.raise_for_status()
            payload = response.json()
        except (requests.RequestException, ValueError) as exc:
            raise WikiScraperError(f"API request failed: {exc}") from exc
        finally:
            if self.request_delay_sec > 0:
                time.sleep(self.request_delay_sec)

        if "error" in payload:
            info = payload["error"].get("info", "unknown API error")
            raise WikiScraperError(f"MediaWiki API error: {info}")
        return payload

    def get_category_members(
        self, category: str = DEFAULT_CATEGORY, limit: int | None = None
    ) -> list[str]:
        """Return page titles (ns=0) in a category, following continuation."""
        titles: list[str] = []
        params: dict[str, Any] = {
            "action": "query",
            "list": "categorymembers",
            "cmtitle": f"Category:{category}",
            "cmnamespace": 0,
            "cmtype": "page",
            "cmlimit": "max",
        }
        while True:
            payload = self._get(params)
            members = payload.get("query", {}).get("categorymembers", [])
            titles.extend(member["title"] for member in members)
            if limit is not None and len(titles) >= limit:
                return titles[:limit]
            if "continue" not in payload:
                return titles
            params.update(payload["continue"])

    def fetch_pages(self, titles: Iterable[str]) -> list[dict[str, Any]]:
        """Fetch wikitext + canonical URL for the given page titles."""
        all_titles = list(titles)
        pages: list[dict[str, Any]] = []
        for start in range(0, len(all_titles), MAX_TITLES_PER_REQUEST):
            batch = all_titles[start : start + MAX_TITLES_PER_REQUEST]
            params: dict[str, Any] = {
                "action": "query",
                "prop": "info|revisions",
                "inprop": "url",
                "rvprop": "ids|timestamp|content",
                "rvslots": "main",
                "titles": "|".join(batch),
                "redirects": 1,
            }
            while True:
                payload = self._get(params)
                raw_pages = payload.get("query", {}).get("pages", [])
                for page in raw_pages:
                    if page.get("missing"):
                        continue
                    revisions = page.get("revisions") or []
                    if not revisions:
                        continue
                    revision = revisions[0]
                    wikitext = (
                        revision.get("slots", {}).get("main", {}).get("content", "")
                    )
                    pages.append(
                        {
                            "pageid": page.get("pageid"),
                            "title": page.get("title", ""),
                            "url": page.get("fullurl")
                            or page.get("canonicalurl", ""),
                            "revision_id": revision.get("revid"),
                            "last_modified": revision.get("timestamp"),
                            "wikitext": wikitext,
                        }
                    )
                if "continue" not in payload:
                    break
                params.update(payload["continue"])
        return pages

    def scrape_splicable_items(
        self, limit: int | None = None, category: str = DEFAULT_CATEGORY
    ) -> dict[str, Any]:
        """Pull category members and their raw wikitext into a JSON-ready dict."""
        titles = self.get_category_members(category=category, limit=limit)
        items = self.fetch_pages(titles)
        # Preserve category ordering where possible.
        order = {title: idx for idx, title in enumerate(titles)}
        items.sort(key=lambda item: order.get(item["title"], len(order)))
        return {
            "source": "growtopiawiki.com",
            "api_url": self.api_url,
            "category": f"Category:{category}",
            "scraped_at": datetime.now(timezone.utc).isoformat(
                timespec="seconds"
            ),
            "item_count": len(items),
            "items": items,
        }


def save_raw_payload(payload: dict[str, Any], output_path: Path) -> Path:
    """Write the raw scrape payload to JSON (creates parent dirs if needed)."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)
    return output_path


def scrape_to_file(
    limit: int | None = 10,
    output_path: Path | None = None,
    category: str = DEFAULT_CATEGORY,
) -> dict[str, Any]:
    """Convenience wrapper: scrape items, save JSON, and return the payload."""
    scraper = WikiScraper()
    payload = scraper.scrape_splicable_items(limit=limit, category=category)
    target = output_path or (RAW_DIR / "splicable_items.json")
    save_raw_payload(payload, target)
    return payload


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Scrape splicable item wikitext from growtopiawiki.com"
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=10,
        help="Maximum number of items to fetch (use 0 for all).",
    )
    parser.add_argument(
        "--category",
        default=DEFAULT_CATEGORY,
        help="Wiki category to scrape (default: Splicable).",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Output JSON path (default: data/raw/splicable_items.json).",
    )
    return parser.parse_args()


def main() -> None:
    """CLI entrypoint for smoke-testing or full raw ingestion."""
    args = _parse_args()
    limit = None if args.limit == 0 else args.limit
    out_path = args.out or (RAW_DIR / "splicable_items.json")

    payload = scrape_to_file(limit=limit, output_path=out_path, category=args.category)

    print(f"Saved {payload['item_count']} items to {out_path}")
    for item in payload["items"]:
        preview = item["wikitext"].splitlines()[0][:90] if item["wikitext"] else ""
        print(f"  - {item['title']}  ({len(item['wikitext'])} chars)  {preview}")


if __name__ == "__main__":
    main()
