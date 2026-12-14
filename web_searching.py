"""Web search wrapper using DuckDuckGo (no API key required)."""

from typing import List
from langchain_community.utilities import DuckDuckGoSearchAPIWrapper


def web_search(web_query: str, num_results: int) -> List[str]:
    """Return up to `num_results` URLs for the given search query."""
    return [
        r["link"]
        for r in DuckDuckGoSearchAPIWrapper().results(web_query, num_results)
    ]
