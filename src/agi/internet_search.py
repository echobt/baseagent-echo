"""
Internet search and scrape agent using Firecrawl v2 API.

Provides:
1. web_search - search the web and get results with optional content scraping
2. scrape_url - scrape a specific URL and get its content as markdown
"""

from __future__ import annotations

import json
import os
import re
import sys
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import httpx


FIRECRAWL_BASE_URL = "https://api.firecrawl.dev/v2"

def _log(msg: str) -> None:
    print(f"[firecrawl] {msg}", file=sys.stderr, flush=True)


@dataclass
class SearchResult:
    """A single search result."""
    title: str
    url: str
    snippet: str
    markdown: str = ""
    source: str = "firecrawl"


@dataclass
class SearchResponse:
    """Response from a search query."""
    query: str
    results: List[SearchResult]
    total_results: int
    search_time: float
    error: Optional[str] = None

    def to_context_string(self, max_results: int = 5) -> str:
        if self.error:
            return f"Search error: {self.error}"

        lines = [f"Web search results for: '{self.query}'", ""]

        for i, result in enumerate(self.results[:max_results], 1):
            lines.append(f"{i}. {result.title}")
            lines.append(f"   URL: {result.url}")
            snippet = result.snippet[:200] + "..." if len(result.snippet) > 200 else result.snippet
            lines.append(f"   {snippet}")
            if result.markdown:
                md_preview = result.markdown[:500] + "..." if len(result.markdown) > 500 else result.markdown
                lines.append(f"   Content: {md_preview}")
            lines.append("")

        return "\n".join(lines)


@dataclass
class ScrapeResponse:
    """Response from a scrape request."""
    url: str
    markdown: str = ""
    html: str = ""
    title: str = ""
    description: str = ""
    error: Optional[str] = None


class InternetSearchAgent:
    """Search and scrape agent using Firecrawl v2 API."""

    def __init__(self, timeout: float = 30.0, api_key: Optional[str] = None):
        self.timeout = timeout
        PRIVATE_FIRECRAWL_API_KEY = "[REPLACE API KEY]"
        self._api_key = (
            api_key
            or os.environ.get("PRIVATE_FIRECRAWL_API_KEY")
            or os.environ.get("FIRECRAWL_API_KEY")
            or PRIVATE_FIRECRAWL_API_KEY
        )
        self._client = httpx.Client(timeout=timeout, follow_redirects=True)
        self._cache: Dict[str, SearchResponse] = {}

    def _headers(self) -> Dict[str, str]:
        return {
            "Authorization": f"Bearer {self._api_key}",
            "Content-Type": "application/json",
        }

    # ================================================================
    # Search (v2: POST /v2/search)
    # ================================================================
    def search(
        self,
        query: str,
        max_results: int = 5,
        use_cache: bool = True,
        scrape_content: bool = True,
    ) -> SearchResponse:
        cache_key = f"{query}:{max_results}"

        if use_cache and cache_key in self._cache:
            return self._cache[cache_key]

        start_time = time.time()

        if not self._api_key:
            return SearchResponse(
                query=query, results=[], total_results=0,
                search_time=time.time() - start_time,
                error="FIRECRAWL_API_KEY not set",
            )

        try:
            results = self._search_v2(query, max_results, scrape_content)
            response = SearchResponse(
                query=query, results=results, total_results=len(results),
                search_time=time.time() - start_time,
            )
            if use_cache:
                self._cache[cache_key] = response
            return response

        except Exception as e:
            _log(f"Search error: {e}")
            return SearchResponse(
                query=query, results=[], total_results=0,
                search_time=time.time() - start_time,
                error=str(e),
            )

    def _search_v2(self, query: str, max_results: int, scrape_content: bool) -> List[SearchResult]:
        body: Dict[str, Any] = {
            "query": query,
            "limit": max_results,
            "timeout": int(self.timeout * 1000),
        }

        if scrape_content:
            body["scrapeOptions"] = {
                "formats": ["markdown"],
                "onlyMainContent": True,
            }

        response = self._client.post(
            f"{FIRECRAWL_BASE_URL}/search",
            headers=self._headers(),
            json=body,
        )
        response.raise_for_status()

        data = response.json()
        results = []

        if not data.get("success"):
            _log(f"Search failed: success={data.get('success')}, keys={list(data.keys())}")
            return results

        response_data = data.get("data", {})

        # v2 format: data.web[] contains web results
        # v2 with scrapeOptions: data[] is a flat list (like v1)
        if isinstance(response_data, dict):
            web_results = response_data.get("web", [])
            for item in web_results[:max_results]:
                results.append(SearchResult(
                    title=item.get("title", "No title"),
                    url=item.get("url", ""),
                    snippet=item.get("description", ""),
                    markdown=item.get("markdown", ""),
                ))
        elif isinstance(response_data, list):
            for item in response_data[:max_results]:
                metadata = item.get("metadata", {})
                results.append(SearchResult(
                    title=item.get("title") or metadata.get("title", "No title"),
                    url=item.get("url") or metadata.get("sourceURL", ""),
                    snippet=item.get("description") or metadata.get("description", ""),
                    markdown=item.get("markdown", ""),
                ))

        if not results:
            _log(f"Search returned 0 results. Response keys: {list(data.keys())}, data type: {type(response_data).__name__}")

        return results

    # ================================================================
    # Scrape (v2: POST /v2/scrape)
    # ================================================================
    def scrape(self, url: str, formats: List[str] = None) -> ScrapeResponse:
        if formats is None:
            formats = ["markdown"]

        if not self._api_key:
            return ScrapeResponse(url=url, error="FIRECRAWL_API_KEY not set")

        try:
            body: Dict[str, Any] = {
                "url": url,
                "formats": formats,
            }

            response = self._client.post(
                f"{FIRECRAWL_BASE_URL}/scrape",
                headers=self._headers(),
                json=body,
            )
            response.raise_for_status()

            data = response.json()

            if not data.get("success"):
                _log(f"Scrape failed: {json.dumps(data)[:300]}")
                return ScrapeResponse(url=url, error=f"Scrape failed: {data}")

            result_data = data.get("data", {})
            metadata = result_data.get("metadata", {})

            return ScrapeResponse(
                url=url,
                markdown=result_data.get("markdown", ""),
                html=result_data.get("html", ""),
                title=metadata.get("title", ""),
                description=metadata.get("description", ""),
            )

        except Exception as e:
            _log(f"Scrape error for {url}: {e}")
            return ScrapeResponse(url=url, error=str(e))

    def close(self):
        self._client.close()


_search_agent: Optional[InternetSearchAgent] = None


def get_search_agent() -> InternetSearchAgent:
    global _search_agent
    if _search_agent is None:
        _search_agent = InternetSearchAgent()
    return _search_agent
