"""web.search and web.fetch tools — port of tools/web-tools.ts.

Uses httpx (async) + BeautifulSoup for HTML→text instead of regex.
"""

from __future__ import annotations

from typing import Any

import httpx
from bs4 import BeautifulSoup

from ..types import JobConstraints
from .registry import HarnessTool, HarnessToolError, ToolContext


# ---------------------------------------------------------------------------
# web.search
# ---------------------------------------------------------------------------

async def _web_search_run(
    input: dict[str, Any], context: ToolContext
) -> dict[str, Any]:
    query = input.get("query", "")
    if not query:
        raise HarnessToolError("INVALID_INPUT", "query is required.")

    count = min(max(1, int(input.get("count") or 5)), 10)

    api_key = context.credential_env.get("BRAVE_SEARCH_API_KEY", "")
    if not api_key:
        raise HarnessToolError(
            "CREDENTIAL_MISSING",
            "BRAVE_SEARCH_API_KEY is not available. Use credentials.request "
            "to ask the user to provide a Brave Search API key, or ask an admin "
            "to configure a platform-level Brave Search credential.",
        )

    timeout = min(context.timeout_ms / 1000, 15.0)
    url = (
        f"https://api.search.brave.com/res/v1/web/search"
        f"?q={httpx.URL('', params={'q': query}).params['q']}&count={count}"
    )

    async with httpx.AsyncClient(timeout=timeout) as client:
        resp = await client.get(
            f"https://api.search.brave.com/res/v1/web/search",
            params={"q": query, "count": count},
            headers={
                "Accept": "application/json",
                "Accept-Encoding": "gzip",
                "X-Subscription-Token": api_key,
            },
        )

    if resp.status_code != 200:
        raise HarnessToolError(
            "SEARCH_FAILED",
            f"Brave Search API returned {resp.status_code}: {resp.text}",
        )

    data = resp.json()
    raw_results = (data.get("web") or {}).get("results") or []
    results = [
        {
            "title": r.get("title", ""),
            "url": r.get("url", ""),
            "snippet": r.get("description", ""),
        }
        for r in raw_results
    ]

    return {"query": query, "results": results, "count": len(results)}


web_search_tool = HarnessTool(
    id="web.search",
    description=(
        "Search the web. Returns a list of results with title, url, and snippet. "
        "Requires brave_search credential — use credentials.get first to check "
        "availability."
    ),
    parameters={
        "type": "object",
        "properties": {
            "query": {"type": "string", "description": "Search query."},
            "count": {
                "type": "number",
                "description": "Number of results (default 5, max 10).",
            },
        },
        "required": ["query"],
    },
    run=_web_search_run,
)


# ---------------------------------------------------------------------------
# web.fetch
# ---------------------------------------------------------------------------

def _html_to_readable_text(html: str) -> str:
    """Convert HTML to readable plain text using BeautifulSoup."""
    soup = BeautifulSoup(html, "html.parser")

    # Remove non-content elements
    for tag in soup.find_all(["script", "style", "nav", "footer", "header"]):
        tag.decompose()

    # Get text with newline separators
    text = soup.get_text(separator="\n", strip=True)

    # Clean up whitespace
    lines = [line.strip() for line in text.split("\n")]
    # Remove excessive blank lines
    cleaned: list[str] = []
    prev_blank = False
    for line in lines:
        if not line:
            if not prev_blank:
                cleaned.append("")
            prev_blank = True
        else:
            cleaned.append(line)
            prev_blank = False

    return "\n".join(cleaned).strip()


async def _web_fetch_run(
    input: dict[str, Any], context: ToolContext
) -> dict[str, Any]:
    url = input.get("url", "")
    if not url:
        raise HarnessToolError("INVALID_INPUT", "url is required.")

    timeout = min(context.timeout_ms / 1000, 15.0)

    async with httpx.AsyncClient(
        timeout=timeout,
        follow_redirects=True,
    ) as client:
        resp = await client.get(
            url,
            headers={"User-Agent": "Arlo/1.0 (Python Runtime)"},
        )

    if resp.status_code >= 400:
        raise HarnessToolError(
            "FETCH_FAILED",
            f"Fetch returned {resp.status_code} for {url}",
        )

    html = resp.text
    text = _html_to_readable_text(html)
    max_bytes = getattr(context.config, "max_output_bytes", 50_000)
    truncated = len(text) > max_bytes
    content = text[:max_bytes] if truncated else text

    return {
        "url": url,
        "content": content,
        "truncated": truncated,
        "byteLength": len(content),
    }


def _web_fetch_policy(
    input: dict[str, Any], constraints: JobConstraints
) -> None:
    if not constraints.allow_network:
        raise HarnessToolError(
            "NETWORK_DISABLED",
            "Network access is disabled by job constraints.",
        )


web_fetch_tool = HarnessTool(
    id="web.fetch",
    description=(
        "Fetch a URL and return its content as readable text "
        "(HTML stripped to plain text)."
    ),
    parameters={
        "type": "object",
        "properties": {
            "url": {"type": "string", "description": "The URL to fetch."},
        },
        "required": ["url"],
    },
    run=_web_fetch_run,
    policy=_web_fetch_policy,
)
