"""Write merged tables into a copy of the DoclingDocument JSON.

A chain of pieces (A on page p, B on p + 1, ...) becomes one TableItem, the first piece's:
  prov      every piece's provs, in order (Docling's convention for an item that spans pages)
  data      the rows of every piece appended; a later piece's header rows are dropped when their words
            equal the first piece's header words (the report repeated the header). num_cols is the widest
            piece; narrower rows are padded with empty cells. Cell bboxes stay in their own page's
            coordinates.
  children  the later pieces' children (captions, footnotes) move to the merged table
  annotations  one note (Docling's `misc` kind, see merge_note) says which pages the pieces came from, how many
            rows each one gave, how many columns each one had and whether those column counts differ
The later pieces are removed from `tables` and from their parent's `children`; every "#/tables/N"
reference in the document is renumbered. Nothing else changes.
"""

from __future__ import annotations

import copy
import json
import re
from collections.abc import Callable

from .features import doc_rows, header_words
from .model import Model, chains_from, predict

REF = re.compile(r"^#/tables/(\d+)$")
NOTE = "merge_v1"  # name of the merge note in a table's annotations


def _header_rows(t: dict) -> set[int]:
    return {c.get("start_row_offset_idx", 0) for c in t["data"].get("table_cells", []) if c.get("column_header")}


def _empty_cell(row: int, col: int) -> dict:
    return {"bbox": None, "row_span": 1, "col_span": 1, "start_row_offset_idx": row, "end_row_offset_idx": row + 1,
            "start_col_offset_idx": col, "end_col_offset_idx": col + 1, "text": "", "column_header": False,
            "row_header": False, "row_section": False, "fillable": False}


def repeated_header(head: dict, piece: dict) -> set[int]:
    """Piece's header rows if they say the same words as head's (they are dropped when merging), else nothing."""
    words = header_words(piece)
    return _header_rows(piece) if words is not None and words == header_words(head) else set()


def merge_data(head: dict, piece: dict) -> int:
    """Append piece's rows to head's data (in place). Returns how many rows were added."""
    hd, pd = head["data"], piece["data"]
    drop = repeated_header(head, piece)
    keep_rows = [i for i in range(pd.get("num_rows", 0)) if i not in drop]
    new_index = {old: hd.get("num_rows", 0) + k for k, old in enumerate(keep_rows)}
    ncols = max(hd.get("num_cols", 0), pd.get("num_cols", 0))
    for c in pd.get("table_cells", []):
        r = c.get("start_row_offset_idx", 0)
        if r not in new_index:
            continue
        c = copy.deepcopy(c)
        span = c.get("end_row_offset_idx", r + 1) - r
        c["start_row_offset_idx"], c["end_row_offset_idx"] = new_index[r], new_index[r] + span
        c["column_header"] = False  # a continuation's first row is data once appended
        hd.setdefault("table_cells", []).append(c)
    grid = hd.get("grid") or []
    for row in grid:  # pad the head's rows to the new width
        row.extend(_empty_cell(row[0]["start_row_offset_idx"] if row and row[0] else 0, j) for j in range(len(row), ncols))
    for old in keep_rows:
        src = (pd.get("grid") or [])[old] if old < len(pd.get("grid") or []) else []
        row = []
        for j in range(ncols):
            if j < len(src):
                c = copy.deepcopy(src[j])
                c["start_row_offset_idx"], c["end_row_offset_idx"] = new_index[old], new_index[old] + 1
                c["column_header"] = False
            else:
                c = _empty_cell(new_index[old], j)
            row.append(c)
        grid.append(row)
    hd["grid"] = grid
    hd["num_rows"] = hd.get("num_rows", 0) + len(keep_rows)
    hd["num_cols"] = ncols
    return len(keep_rows)


def merge_note(table: dict) -> dict | None:
    """The note merge_chains left on a merged table, or None for a table that was not merged:
    {"pages": first page of each piece, "rows": rows each piece gave, "cols": each piece's own column count,
    "columns_differ": True if those counts are not all the same}"""
    for a in table.get("annotations", []):
        if a.get("kind") == "misc" and NOTE in a["content"]:
            return a["content"][NOTE]
    return None


def _walk(x, fn):
    if isinstance(x, dict):
        for k, v in x.items():
            if isinstance(v, str) and k in ("$ref", "self_ref"):
                x[k] = fn(v)
            else:
                _walk(v, fn)
    elif isinstance(x, list):
        for v in x:
            _walk(v, fn)


def merge_chains(doc: dict, chains: list[list[str]], note: bool = True) -> dict:
    """A merged copy of doc. chains: lists of table refs, each in reading order (2 or more pieces).
    note=False leaves the merge note out (docling-core prints it as text when it exports to Markdown)."""
    out = json.loads(json.dumps(doc))
    if not chains:
        return out
    tables = {t["self_ref"]: t for t in out["tables"]}
    index = {it["self_ref"]: it for key in ("texts", "tables", "pictures", "groups", "key_value_items", "form_items")
             for it in out.get(key, [])}
    index["#/body"] = out["body"]
    removed: dict[str, str] = {}  # removed piece -> its chain's head
    for chain in chains:
        head = tables[chain[0]]
        pages = [tables[ref]["prov"][0]["page_no"] for ref in chain]
        cols = [tables[ref]["data"].get("num_cols", 0) for ref in chain]  # before merging widens the head
        rows = [head["data"].get("num_rows", 0)]
        for ref in chain[1:]:
            piece = tables[ref]
            head["prov"].extend(piece.get("prov", []))
            rows.append(merge_data(head, piece))
            for child in piece.get("children", []):
                head.setdefault("children", []).append(child)
                it = index.get(child["$ref"])
                if it is not None:
                    it["parent"] = {"$ref": head["self_ref"]}
            for key in ("footnotes", "references"):
                head.setdefault(key, []).extend(piece.get(key, []))
            parent = index.get((piece.get("parent") or {}).get("$ref", ""))
            if parent is not None:
                parent["children"] = [c for c in parent.get("children", []) if c["$ref"] != ref]
            removed[ref] = chain[0]
        if note:
            content = {"pages": pages, "rows": rows, "cols": cols, "columns_differ": len(set(cols)) > 1}
            head.setdefault("annotations", []).append({"kind": "misc", "content": {NOTE: content}})
    kept = [t for t in out["tables"] if t["self_ref"] not in removed]
    renumber = {t["self_ref"]: f"#/tables/{i}" for i, t in enumerate(kept)}
    renumber.update({ref: renumber[head] for ref, head in removed.items()})  # any stray reference -> merged table
    out["tables"] = kept
    _walk(out, lambda r: renumber.get(r, r) if REF.match(r) else r)
    return out


def merge_doc(doc: dict, model: Model, skip: set[str] = frozenset(), note: bool = True,
              second_opinion: Callable[[dict], bool | None] | None = None) -> tuple[dict, list, list[dict]]:
    """One document from start to end: its merged copy, the chains of tables that were joined (merge_chains), and one
    prediction per candidate pair (model.predict). skip: refs of its tables that are not data tables.
    second_opinion: asked about every pass_on pair, says whether it is one table, or None if it doesn't know either."""
    preds = predict(model, doc_rows("", doc, skip))
    if second_opinion is not None:
        for p in preds:
            if p["decision"] == "pass_on" and (same := second_opinion(p)) is not None:
                p["decision"] = "merge" if same else "separate"
    chains = chains_from(preds).get("", [])
    return merge_chains(doc, chains, note), chains, preds
