"""Character search service using 字头.json."""
from __future__ import annotations

import json
from typing import List

from backend.config import DEFAULT_ZITOU_JSON

_zitou_cache: dict | None = None


def _load_zitou() -> dict:
    global _zitou_cache
    if _zitou_cache is not None:
        return _zitou_cache
    with open(DEFAULT_ZITOU_JSON, "r", encoding="utf-8") as f:
        _zitou_cache = json.load(f)
    return _zitou_cache


def search_characters(query: str, limit: int = 50) -> List[dict]:
    zitou = _load_zitou()
    results = []
    q = query.strip()
    if not q:
        return []

    for char_id, info in zitou.items():
        codepoint = info.get("码点", "")
        lidings = info.get("隶定", [])

        score = 0
        if q == codepoint:
            score = 100
        elif q in codepoint:
            score = 50
        for li in lidings:
            if q == li:
                score = max(score, 90)
            elif q in li:
                score = max(score, 40)

        if score > 0:
            results.append({
                "id": char_id,
                "codepoint": codepoint,
                "lidings": lidings,
                "_score": score,
            })

    results.sort(key=lambda x: x["_score"], reverse=True)
    for r in results:
        del r["_score"]
    return results[:limit]


def get_character_info(char_id: str) -> dict | None:
    zitou = _load_zitou()
    entry = zitou.get(char_id)
    if entry:
        return {
            "id": char_id,
            "codepoint": entry.get("码点", ""),
            "lidings": entry.get("隶定", []),
        }
    return None


# ---- Reverse index: codepoint → canonical entry ----
_reverse_cache: dict | None = None


def _get_reverse_index() -> dict:
    """Build a reverse lookup: any searchable string → {id, codepoint, lidings}."""
    global _reverse_cache
    if _reverse_cache is not None:
        return _reverse_cache
    zitou = _load_zitou()
    _reverse_cache = {}
    for char_id, info in zitou.items():
        cp = info.get("码点", "")
        if cp:
            _reverse_cache[cp] = {"id": char_id, "codepoint": cp, "lidings": info.get("隶定", [])}
        for li in info.get("隶定", []):
            if li and li not in _reverse_cache:
                _reverse_cache[li] = {"id": char_id, "codepoint": cp, "lidings": info.get("隶定", [])}
    return _reverse_cache


def resolve_categories(categories: List[str]) -> dict:
    """Batch resolve category strings to display forms.

    For each category string:
    - If it's a 字头.json key → return its codepoint
    - If it matches a codepoint or liding → return the codepoint
    - Otherwise → return the input string as-is
    """
    zitou = _load_zitou()
    reverse = _get_reverse_index()
    result = {}
    for cat in categories:
        cat = str(cat).strip()
        if not cat or cat == "?":
            result[cat] = "?"
        elif cat in zitou:
            # cat is a 字头.json key like "p8w7ujqanz"
            result[cat] = zitou[cat].get("码点", cat)
        elif cat in reverse:
            # cat is a codepoint or liding
            result[cat] = reverse[cat]["codepoint"]
        else:
            # cat might already be a Chinese character — return as-is
            result[cat] = cat
    return result
