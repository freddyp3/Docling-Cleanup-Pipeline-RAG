"""Table merging v1 pair features.

One row per candidate pair (A ends on page p, B starts on page p + 1, consecutive data tables in reading
order, from `candidate_pairs`), computed from 02_post_processed only. Conditional features are 0 when
they don't apply. The feature list and the dev evidence behind each one are in src/merging/README.md.
"""

from __future__ import annotations

import re
import unicodedata
from collections import defaultdict

from src.benchmark.tables import box, candidate_pairs, page_height, reading_order

FEATURES = [
    "num_same", "num_diff", "num_b_only",
    "hdr_match", "hdr_mismatch", "col_ratio", "any_empty",
    "heading_between", "paragraph_between", "n_between",
    "space_below_a", "space_above_b", "aligned",
]  # fmt: skip

REPEATED_PAGES = 3  # text on this many pages or more is a running header / footer
PARAGRAPH = 120  # body text longer than this between A and B is a paragraph
TITLE_MAX = 250  # longer texts are not table titles
TITLE_LOOKBACK = 2  # reading-order items before a table searched for its title
HEADER_ROWS = 3  # header rows used for the header-word comparison
ALIGN_TOL = 0.03  # left / right edges within this share of the page width count as aligned

# "Table 4-1", "TABLE 10.2", "Table A-1", "TABLE APPENDIX H.1", "Tableau 3", "Tab. 2". The number must contain
# a digit: "Table name ..." is not a title.
TITLE = re.compile(r"^\s*(?:table|tableau|tab\.)\s*((?:appendix\s+)?[A-Z]{0,2}[\-–.]?\d[\w.\-–]*)", re.I)


def norm(s: str | None) -> str:
    return re.sub(r"\s+", " ", unicodedata.normalize("NFKC", s or "")).strip().lower()


def table_number(s: str | None) -> str | None:
    """'Table 14-2: ...' -> '14-2'; separators (- – . --) unified to '-', lower case, 'appendix' dropped."""
    m = TITLE.match(s or "")
    if not m:
        return None
    n = re.sub(r"^appendix\s+", "", m.group(1).strip(".:-–").lower())
    return re.sub(r"[\-–.]+", "-", n)


def first_row_text(t: dict) -> str:
    g = t.get("data", {}).get("grid") or []
    if not g:
        return ""
    return " ".join(dict.fromkeys(c.get("text", "") for c in g[0])).strip()  # spanning cells repeat


class DocIndex:
    """What the features need from one 02 document, computed once."""

    def __init__(self, doc: dict):
        self.doc = doc
        self.order = reading_order(doc)
        self.pos = {it["self_ref"]: i for i, it in enumerate(self.order)}
        self.tables = {t["self_ref"]: t for t in doc["tables"]}
        self.texts = {t["self_ref"]: t.get("text", "") for t in doc["texts"]}
        self.caption_owner = {c["$ref"]: t["self_ref"] for t in doc["tables"] for c in t.get("captions", [])}
        pages_of: dict[str, set[int]] = defaultdict(set)
        for t in doc["texts"]:
            if t.get("prov"):
                pages_of[norm(t.get("text"))].add(t["prov"][0]["page_no"])
        self.repeated = {k for k, v in pages_of.items() if k and len(v) >= REPEATED_PAGES}
        self._titles: dict[str, tuple[str | None, str | None]] = {}

    def title(self, ref: str) -> tuple[str | None, str | None]:
        """(number, title text) of a table, or (None, None). Looks at its own captions, the 2 items before it
        in reading order that are not another table's caption, and its own first grid row."""
        if ref in self._titles:
            return self._titles[ref]
        t, i = self.tables[ref], self.pos.get(ref)
        cands = [self.texts.get(c["$ref"], "") for c in t.get("captions", [])]
        if i is not None:
            cands += [it.get("text", "") for it in reversed(self.order[max(0, i - TITLE_LOOKBACK):i])
                      if it.get("label") != "table" and self.caption_owner.get(it["self_ref"], ref) == ref]
        cands.append(first_row_text(t))
        out: tuple[str | None, str | None] = (None, None)
        for s in cands:
            n = table_number(s)
            if n and len(s) < TITLE_MAX:
                out = (n, s)
                break
        self._titles[ref] = out
        return out


def header_words(t: dict) -> list[str] | None:
    """Words of the table's header rows (cells joined, repeated spanning cells once), or None without one."""
    d = t.get("data", {})
    rows = sorted({c.get("start_row_offset_idx", 0) for c in d.get("table_cells", []) if c.get("column_header")})
    g = d.get("grid") or []
    cells: list[str] = []
    for i in rows[:HEADER_ROWS]:
        if i >= len(g):
            continue
        for c in g[i]:
            x = norm(c.get("text"))
            if x and (not cells or cells[-1] != x):
                cells.append(x)
    words = re.sub(r"[^a-z0-9]+", " ", " ".join(cells)).split()
    return words or None


def is_empty(t: dict) -> bool:
    d = t.get("data", {})
    return not d.get("grid") or not d.get("num_rows") or not d.get("num_cols")


def between(ix: DocIndex, a: str, b: str) -> list[dict]:
    """Reading-order items after A and before B, without running headers / footers and without A's and B's own children
    (A's caption follows A in reading order but sits above A on the page)."""
    own = {c["$ref"] for t in (ix.tables[a], ix.tables[b]) for c in t.get("children", [])}
    return [it for it in ix.order[ix.pos[a] + 1:ix.pos[b]]
            if it["self_ref"] not in own and norm(it.get("text")) not in ix.repeated]


def pair_features(ix: DocIndex, a: str, b: str) -> dict:
    A, B = ix.tables[a], ix.tables[b]
    doc = ix.doc
    pa, pb = A["prov"][-1]["page_no"], B["prov"][0]["page_no"]
    ha, hb = page_height(doc, pa), page_height(doc, pb)
    wa, wb = doc["pages"][str(pa)]["size"]["width"], doc["pages"][str(pb)]["size"]["width"]
    ba, bb = box(A["prov"][-1]["bbox"], ha), box(B["prov"][0]["bbox"], hb)
    f: dict = {}

    na, nb = ix.title(a)[0], ix.title(b)[0]
    f["num_same"] = int(na is not None and nb is not None and na == nb)
    f["num_diff"] = int(na is not None and nb is not None and na != nb)
    f["num_b_only"] = int(na is None and nb is not None)

    empty = is_empty(A) or is_empty(B)
    f["any_empty"] = int(empty)
    wa_, wb_ = (None, None) if empty else (header_words(A), header_words(B))
    both = wa_ is not None and wb_ is not None
    f["hdr_match"] = int(both and wa_ == wb_)
    f["hdr_mismatch"] = int(both and wa_ != wb_)
    ca, cb = A["data"].get("num_cols", 0), B["data"].get("num_cols", 0)
    f["col_ratio"] = 0.0 if empty else min(ca, cb) / max(ca, cb)

    items = between(ix, a, b)
    f["heading_between"] = int(any(it.get("label") in ("section_header", "title") and not table_number(it.get("text"))
                                   for it in items))
    f["paragraph_between"] = int(any(it.get("label") == "text" and len(it.get("text", "")) > PARAGRAPH for it in items))
    f["n_between"] = len(items)

    f["space_below_a"] = max(0.0, 1 - ba[3] / ha)
    f["space_above_b"] = max(0.0, bb[1] / hb)
    edge = max(abs(ba[0] / wa - bb[0] / wb), abs(ba[2] / wa - bb[2] / wb))
    f["aligned"] = int(edge < ALIGN_TOL)
    return f


def doc_rows(name: str, doc: dict, skip: set[str] = frozenset()) -> list[dict]:
    """One row per candidate pair: ids (doc, a, b, page_a, page_b) and FEATURES."""
    ix = DocIndex(doc)
    rows = []
    for p in candidate_pairs(doc, skip):
        rows.append({"doc": name, "a": p["a"], "b": p["b"], "page_a": p["page_a"], "page_b": p["page_b"],
                     **pair_features(ix, p["a"], p["b"])})
    return rows
