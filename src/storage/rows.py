"""A DoclingDocument as database rows: its texts, pictures and tables.

Pure functions without a database. Everything they return is clean (see strip), so PostgreSQL takes it as it is. Image bytes are
in no row: they stay in the checkpoint. The rows have no document id, the Store puts it in front.
"""

from __future__ import annotations

import math
import re

TEXT_COLUMNS = ("ref", "page", "position", "content_layer", "label", "text")
PICTURE_COLUMNS = ("ref", "page", "position", "content_layer", "label", "caption", "box")
TABLE_COLUMNS = (*PICTURE_COLUMNS, "num_rows", "num_cols", "cells", "text")

WITH_ROW = ("texts", "pictures", "tables")
WITHOUT_ROW = ("groups", "key_value_items", "form_items")
UNSTORABLE = re.compile("[\x00\ud800-\udfff]")


def strip(value):
    """A copy of a JSON value without what PostgreSQL refuses in text or jsonb: the character U+0000 and lone surrogates are
    taken out of strings and dict keys (text from PDFs has them), nan and infinity become None."""
    if isinstance(value, str):
        return UNSTORABLE.sub("", value)
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, dict):
        return {strip(k): strip(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [strip(v) for v in value]
    return value


def positions(doc: dict) -> dict[str, int]:
    """ref -> reading position, from 0, with one counter over texts, pictures and tables. A container comes before its children.
    Groups and others without a row get no number. Items that can't be reached from the body are missing.

    A loop instead of recursion, and no item twice, so that a deep tree or a circle in it does no harm."""
    items = {item["self_ref"]: (item, key in WITH_ROW) for key in (*WITHOUT_ROW, *WITH_ROW) for item in doc.get(key) or []}
    order: dict[str, int] = {}
    seen: set[str] = set()
    waiting = _children(doc.get("body") or {})
    while waiting:
        ref = waiting.pop()
        if ref in seen or ref not in items:
            continue
        seen.add(ref)
        item, has_row = items[ref]
        if has_row:
            order[ref] = len(order)
        waiting.extend(_children(item))
    return order


def text_rows(doc: dict, order: dict[str, int]) -> list[tuple]:
    """One row per text, as in TEXT_COLUMNS. order: from positions()."""
    return [_clean(*_place(t, order), t.get("text") or "") for t in doc.get("texts") or []]


def picture_rows(doc: dict, order: dict[str, int]) -> list[tuple]:
    """One row per picture, as in PICTURE_COLUMNS. order: from positions()."""
    texts = _texts(doc)
    return [_clean(*_place(p, order), _caption(p, texts), _box(p, doc)) for p in doc.get("pictures") or []]


def table_rows(doc: dict, order: dict[str, int]) -> list[tuple]:
    """One row per table, as in TABLE_COLUMNS. order: from positions()."""
    texts = _texts(doc)
    rows = []
    for t in doc.get("tables") or []:
        data = t.get("data") or {}
        cells = _cells(data)
        size = _whole(data.get("num_rows")), _whole(data.get("num_cols"))
        rows.append(_clean(*_place(t, order), _caption(t, texts), _box(t, doc), *size, cells, _table_text(cells)))
    return rows


def _clean(*values) -> tuple:
    return tuple(strip(v) for v in values)


def _whole(value, default: int | None = None) -> int | None:
    return value if isinstance(value, int) and not isinstance(value, bool) else default


def _children(item: dict) -> list[str]:
    """Refs of the children, last one first (the order for a stack)."""
    return [c["$ref"] for c in reversed(item.get("children") or []) if "$ref" in c]


def _first_prov(item: dict) -> dict:
    """Where the item is, or where it starts: a joined table has one prov per piece."""
    return (item.get("prov") or [{}])[0]


def _place(item: dict, order: dict[str, int]) -> tuple:
    """The first five columns, the same in all three tables."""
    ref = item["self_ref"]
    return ref, _whole(_first_prov(item).get("page_no")), order.get(ref), item.get("content_layer"), item.get("label")


def _texts(doc: dict) -> dict[str, str]:
    return {t["self_ref"]: t.get("text") or "" for t in doc.get("texts") or []}


def _caption(item: dict, texts: dict[str, str]) -> str:
    """The caption's texts joined with a space (Docling may split a caption into blocks), "" without one."""
    found = (texts.get(c.get("$ref"), "") for c in item.get("captions") or [])
    return " ".join(text for text in found if text)


def _box(item: dict, doc: dict) -> list[float] | None:
    """[left, top, right, bottom] as fractions of the page from its top left, or None if the box or the page size isn't known."""
    prov = _first_prov(item)
    bbox = prov.get("bbox") or {}
    size = ((doc.get("pages") or {}).get(str(prov.get("page_no"))) or {}).get("size") or {}
    numbers = [*(bbox.get(side) for side in "ltrb"), size.get("width"), size.get("height")]
    if not all(isinstance(n, (int, float)) and math.isfinite(n) for n in numbers):
        return None
    left, top, right, bottom, width, height = numbers
    if width <= 0 or height <= 0:
        return None
    if bbox.get("coord_origin", "BOTTOMLEFT") != "TOPLEFT":
        top, bottom = height - top, height - bottom
    return [left / width, top / height, right / width, bottom / height]


def _cells(data: dict) -> list[dict]:
    return [
        {
            "row": _whole(c.get("start_row_offset_idx"), 0),
            "col": _whole(c.get("start_col_offset_idx"), 0),
            "row_span": _whole(c.get("row_span"), 1),
            "col_span": _whole(c.get("col_span"), 1),
            "header": bool(c.get("column_header")),
            "text": c.get("text") or "",
        }
        for c in data.get("table_cells") or []
    ]


def _table_text(cells: list[dict]) -> str:
    """A line per row, its cells joined with " | ". A spanning cell is there once, where it starts, so a row in which no cell
    starts has no line. Line breaks inside a cell become spaces."""
    lines: dict[int, list[str]] = {}
    for c in sorted(cells, key=lambda c: (c["row"], c["col"])):
        lines.setdefault(c["row"], []).append(" ".join(c["text"].split()))
    return "\n".join(" | ".join(line) for line in lines.values())
