"""Annotation read/write with atomic save and version tracking."""
from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from typing import Optional

from backend.config import get_annotations_path
from backend.schemas.annotation import AnnotationData, CharacterAnnotation


def _load_raw(project_id: str) -> dict:
    path = get_annotations_path(project_id)
    if path.exists():
        try:
            with open(path, "r", encoding="utf-8") as f:
                return json.load(f)
        except (json.JSONDecodeError, Exception) as e:
            print(f"[WARN] Failed to load annotations.json for {project_id}: {e}")
            backup = str(path) + ".bak"
            try: os.replace(path, backup)
            except: pass
    return {"project_id": project_id, "project_name": project_id, "created_at": _now_iso(), "images": {}}


def _save_raw(project_id: str, data: dict) -> None:
    path = get_annotations_path(project_id)
    tmp = str(path) + ".tmp"
    # Sanitize and validate JSON before writing
    try:
        raw = json.dumps(data, ensure_ascii=False, indent=2)
        json.loads(raw)  # verify round-trip
    except Exception as e:
        print(f"[WARN] Failed to encode annotations.json, falling back to ASCII: {e}")
        raw = json.dumps(data, ensure_ascii=True, indent=2)
    with open(tmp, "w", encoding="utf-8") as f:
        f.write(raw)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def get_annotations(project_id: str, filename: str) -> Optional[AnnotationData]:
    raw = _load_raw(project_id)
    images = raw.get("images", {})
    entry = images.get(filename)
    if entry is None:
        return None
    return AnnotationData(
        pre_annotated=entry.get("pre_annotated", False),
        user_modified=entry.get("user_modified", False),
        characters=[CharacterAnnotation(**c) for c in entry.get("characters", [])],
        edges=entry.get("edges", []),
        chains=entry.get("chains", []),
    )


def save_annotations(
    project_id: str,
    filename: str,
    data: AnnotationData,
    version: Optional[int] = None,
) -> dict:
    raw = _load_raw(project_id)
    images = raw.get("images", {})

    current_version = raw.get("_version", 0)
    if version is not None and version != current_version:
        raise ValueError(f"Version conflict: expected {version}, got {current_version}")

    images[filename] = {
        "pre_annotated": data.pre_annotated,
        "user_modified": True,
        "characters": [c.model_dump() for c in data.characters],
        "edges": [[int(u), int(v)] for u, v in data.edges],
        "chains": [[int(idx) for idx in chain] for chain in data.chains],
    }

    new_version = current_version + 1
    raw["images"] = images
    raw["_version"] = new_version
    _save_raw(project_id, raw)
    return {"status": "saved", "version": new_version, "user_modified": True}


def save_preannotation_result(
    project_id: str, filename: str, chars: list, edges: list, chains: list,
) -> None:
    raw = _load_raw(project_id)
    images = raw.get("images", {})
    images[filename] = {
        "pre_annotated": True,
        "user_modified": False,
        "characters": chars,
        "edges": [[int(u), int(v)] for u, v in edges],
        "chains": [[int(idx) for idx in chain] for chain in chains],
    }
    raw["images"] = images
    raw["_version"] = raw.get("_version", 0) + 1
    _save_raw(project_id, raw)


def search_in_project(project_id: str, query: str) -> list:
    """Search for text in all annotated chains of a project. Returns list of matches."""
    from backend.services.character_service import resolve_categories
    raw = _load_raw(project_id)
    images = raw.get("images", {})
    results = []
    q = query.strip()
    if not q:
        return results

    for fname, entry in images.items():
        chars = entry.get("characters", [])
        chains = entry.get("chains", [])
        if not chains:
            continue

        # Build char map: id → category
        cat_map = {c["id"]: c.get("category", "") for c in chars}

        # Resolve all categories at once
        all_cats = list(cat_map.values())
        resolved = resolve_categories(all_cats) if all_cats else {}

        def to_ch(cid: int) -> str:
            cat = cat_map.get(cid, "")
            return resolved.get(cat, cat) or "□"

        for ci, chain in enumerate(chains):
            text = "".join(to_ch(int(idx)) for idx in chain)
            if q in text:
                results.append({
                    "filename": fname,
                    "chain_index": ci,
                    "chain_text": text,
                    "match_char_count": len(chain),
                })

    return results


def _compute_chains(chars: list, edges: list) -> list:
    """Compute chains from edges. Returns list of lists of char indices."""
    in_deg = {}
    nxt = {}
    ids = {c["id"] for c in chars}
    for u, v in edges:
        nxt[int(u)] = int(v)
        in_deg[int(v)] = in_deg.get(int(v), 0) + 1
        in_deg.setdefault(int(u), 0)
    visited = set()
    chains = []
    roots = [i for i in ids if in_deg.get(i, 0) == 0]
    for r in roots:
        chain = []
        cur = r
        while cur is not None and cur not in visited:
            visited.add(cur)
            chain.append(cur)
            cur = nxt.get(cur)
        if chain:
            chains.append(chain)
    for i in ids:
        if i not in visited:
            chains.append([i])
    return chains


def _build_label_lookup() -> dict:
    """Build a reverse lookup: any category string → 字头.json ID.

    Returns a dict where keys can be codepoints (like '日') or lidings,
    and values are the corresponding 字头.json keys (like 'p8w7ujqanz').
    """
    from backend.services.character_service import _load_zitou
    zitou = _load_zitou()
    lookup = {}
    for zid, info in zitou.items():
        cp = info.get("码点", "")
        if cp:
            lookup[cp] = zid
        for li in info.get("隶定", []):
            if li:
                lookup.setdefault(li, zid)
    return lookup


def export_as_data_json(project_id: str) -> list:
    """Export annotations in data.json-compatible format.

    Categories are resolved: if the category is a Chinese character,
    it looks up the corresponding 字头.json ID. Otherwise uses as-is.
    """
    raw = _load_raw(project_id)
    images = raw.get("images", {})
    label_lookup = _build_label_lookup()
    result = []

    for fname, entry in images.items():
        chars = entry.get("characters", [])
        edges = entry.get("edges", [])
        chains = entry.get("chains") or _compute_chains(chars, edges)
        if not chars:
            continue

        stem = fname.rsplit(".", 1)[0] if "." in fname else fname

        groups = []
        for ci, chain in enumerate(chains):
            chars_in_chain = []
            for order, cid in enumerate(chain):
                ch = next((c for c in chars if c["id"] == cid), None)
                if ch is None:
                    continue
                cat = str(ch.get("category", ""))
                # Resolve: if cat is a known codepoint/liding → use 字头.json ID
                label = label_lookup.get(cat, cat)
                bbox = ch["bbox"]  # [x, y, w, h]
                chars_in_chain.append({
                    "Position": f"{int(bbox[0])},{int(bbox[1])},{int(bbox[2])},{int(bbox[3])}",
                    "OrderNumber": order,
                    "SeatFont": 0,
                    "Mark": -1,
                    "Label": label,
                    "SubLabel": label,
                })
            if chars_in_chain:
                groups.append({
                    "GroupCategory": f"InscriptionSentence{ci + 1}",
                    "RecordUtilOracleCharVoList": chars_in_chain,
                })

        result.append({
            "Facsimile": f"facsimile/{fname}",
            "Rubbing": f"rubbing/{fname}",
            "RubbingName": stem,
            "RecordUtilSentenceGroupVoList": groups,
        })

    return result
    raw = _load_raw(project_id)
    return list(raw.get("images", {}).keys())


def get_unannotated_filenames(project_id: str) -> list:
    raw = _load_raw(project_id)
    images = raw.get("images", {})
    return [k for k, v in images.items() if not v.get("pre_annotated", False)]
