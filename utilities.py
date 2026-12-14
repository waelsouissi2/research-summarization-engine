"""Utility helpers for parsing LLM JSON responses."""

import json
import re


def to_obj(s: str):
    """Parse a JSON string (stripping optional markdown code fences) into a Python object."""
    if not isinstance(s, str):
        return {}
    cleaned = s.strip()
    # Strip ```json ... ``` or ``` ... ``` fences if the LLM wraps its JSON output
    fence_match = re.match(r"^```(?:json)?\s*(.*?)\s*```$", cleaned, re.DOTALL | re.IGNORECASE)
    if fence_match:
        cleaned = fence_match.group(1).strip()
    try:
        return json.loads(cleaned)
    except Exception:
        return {}
