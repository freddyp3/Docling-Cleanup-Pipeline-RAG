"""List-of-tables information for table merging (variants `rule` and `lotfeat`).

The list of tables is the front-matter list of every data table with its page. It was extracted once per
doc by Claude Code subagents reading the rendered list pages, into <data>/lists_of_tables/<doc>.json:
entries with `number`, `title`, `printed_page`, `pdf_page`. Lists are not fully reliable (numbers that
disagree with the captions, wrong pages, tables listed twice or missing), so a table is matched to an entry
by number OR by title words.

For a pair (A on page p, B on page p + 1):
  lot_unknown        the doc has no usable list (no entries with a PDF page, or no printed page numbers)
  lot_b_is_new       a listed table starts on p + 1 and B carries its number or title
  lot_new_not_b      a listed table starts on p + 1 but B is not that table (edge case, D14; logged)
  lot_no_new         no listed table starts on p + 1

Hard rule (variant `rule`, D14 / D15): decides only what the list lets it decide, the model does the rest.
  lot_b_is_new                                         -> separate
  lot_no_new, B has no title, a listed table starts
  on or before p                                       -> merge
  anything else                                        -> no decision
"""

from __future__ import annotations

import json
import re
import unicodedata
from pathlib import Path

from .features import DocIndex, norm, table_number

LOT_FEATURES = ["lot_unknown", "lot_b_is_new", "lot_new_not_b", "lot_no_new"]
LOT_FOLDER = "lists_of_tables"
TITLE_SIM = 0.6  # Jaccard similarity of title words for a title match
STOP = {"the", "of", "and", "for", "in", "a", "an", "to", "on", "at", "by", "with", "table", "tableau"}


def entry_number(e: dict) -> str | None:
    n = e.get("number")
    if not n:
        return table_number(e.get("label") or "")
    n = re.sub(r"^appendix\s+", "", str(n).strip(".:-–").lower())
    return re.sub(r"[\-–.]+", "-", n)


def words(s: str | None) -> set[str]:
    return {w for w in re.sub(r"[^a-z0-9]+", " ", norm(s)).split() if w not in STOP}


def title_words(s: str | None) -> set[str]:
    """Words of a title without its 'Table N' label."""
    s = norm(s)
    m = re.match(r"^\s*(?:table|tableau|tab\.)\s*\S+\s*[:.\-–]?\s*", s)
    return words(s[m.end():] if m else s)


def similar(a: set[str], b: set[str]) -> bool:
    return bool(a) and bool(b) and len(a & b) / len(a | b) >= TITLE_SIM


class ListOfTables:
    def __init__(self, data: dict | None):
        data = data or {}
        self.entries = [
            {"number": entry_number(e), "words": words(e.get("title")), "page": e.get("pdf_page"), "raw": e}
            for e in data.get("entries", [])
        ]
        self.usable = bool(data.get("has_page_numbers", True)) and any(e["page"] for e in self.entries)

    @classmethod
    def load(cls, data_dir: Path, doc: str) -> "ListOfTables":
        folder = data_dir / LOT_FOLDER
        for p in folder.glob("*.json") if folder.is_dir() else []:
            if unicodedata.normalize("NFC", p.stem) == unicodedata.normalize("NFC", doc):
                return cls(json.loads(p.read_text()))
        return cls(None)

    def starting_on(self, page: int) -> list[dict]:
        return [e for e in self.entries if e["page"] == page]

    def matches(self, entry: dict, number: str | None, title: str | None) -> bool:
        return (number is not None and entry["number"] == number) or similar(entry["words"], title_words(title))


def pair_lot(ix: DocIndex, lot: ListOfTables, a: str, b: str, page_a: int, page_b: int) -> dict:
    """LOT_FEATURES plus the hard rule's answer (`lot_rule`: 'merge' / 'separate' / '') and why."""
    f = {k: 0 for k in LOT_FEATURES}
    f["lot_rule"], f["lot_why"] = "", ""
    if not lot.usable:
        f["lot_unknown"] = 1
        f["lot_why"] = "no usable list of tables"
        return f
    nb, tb = ix.title(b)
    starts = lot.starting_on(page_b)
    hit = [e for e in starts if (nb or tb) and lot.matches(e, nb, tb)]
    if hit:
        f["lot_b_is_new"] = 1
        f["lot_rule"], f["lot_why"] = "separate", f"B is listed table {hit[0]['raw'].get('label') or hit[0]['number']} starting on p.{page_b}"
    elif starts:
        f["lot_new_not_b"] = 1
        f["lot_why"] = f"listed table {starts[0]['raw'].get('label') or starts[0]['number']} starts on p.{page_b} but B isn't it"
    else:
        f["lot_no_new"] = 1
        if nb is None and any(e["page"] and e["page"] <= page_a for e in lot.entries):
            f["lot_rule"], f["lot_why"] = "merge", f"no listed table starts on p.{page_b} and B has no title"
        else:
            f["lot_why"] = "no listed table starts on p.%d, but B has a title or nothing is listed before p.%d" % (page_b, page_a)
    return f
