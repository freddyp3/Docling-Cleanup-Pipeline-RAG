"""Pre-decide table-merging candidate pairs with a deterministic rule, and flag the rest for review.

For every candidate pair in 03_manual_refined/tables/<doc>.json, a rule on 02_post_processed says
merge, separate or unclear (with a reason). Then:

  rule merge/separate AND the suggestion agrees AND the suggestion is sure
      -> decided: merge = the rule's answer, source = "auto"
  anything else (rule unclear, rule and suggestion disagree, suggestion unsure)
      -> left undecided, "flag" says why, for review in the Data tables tab

Table of contents: if both A and B look like a table of contents (or list of figures / tables), the
pair is decided from the suggestion whatever the rule says (source "auto", auto_why says so); the
reviewer trusts the suggestions on these. Such pairs carry "toc": true.

Manual decisions (source "manual") are never touched. Every pair gets "rule": {"merge", "why"}.

    python scripts/flag_table_pairs.py            # write
    python scripts/flag_table_pairs.py --dry-run  # counts only

Rule, in order (texts repeated on 3+ pages of the doc count as page headers and are ignored):
  1. a "continued" marker ("(cont'd)", "continued", "(suite)", ...) in B's caption, a short item
     between A and B, or B's first row                                      -> merge
  2. B has a table title ("Table 10-2 ...") as caption or between: same number as A's caption
     -> merge, otherwise                                                     -> separate
  3. a section heading between A and B                                       -> separate
  4. a body paragraph (text over 120 characters) between A and B             -> separate
  5. same column count and B's first row equals A's first row (header repeats) -> merge
  6. same column count, A ends in the bottom quarter of its page, B starts in the top 30%,
     nothing between                                                         -> merge
  7. otherwise                                                               -> unclear
"""

from __future__ import annotations

import argparse
import gc
import json
import re
import sys
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from src.benchmark.tables import BASE_STAGE, box, json_files, page_height, reading_order  # noqa: E402

CONT = re.compile(r"\(\s*(?:cont(?:inued|'d|d|\.)?|ctnd\.?|suite)\s*\)|\bcontinued\b|\bcont'd\b|\bcont\.|\bctnd\b", re.I)
TITLE = re.compile(r"^\s*(?:table|tableau|tab\.)\s*[\dA-Z]", re.I)
NUM = re.compile(r"^\s*(?:table|tableau|tab\.)\s*([\dA-Z][\w.\-–]*)", re.I)
PAGE = re.compile(r"^\(?[ivxlc]+\)?$|^\d{1,4}$|^[a-z]?\d{1,3}\s*[-–.]\s*\d{1,4}$|^[a-z]-?\d{1,3}$", re.I)
LEADER = re.compile(r"\.{4,}|…{2,}|(\. ){3,}")
ENTRY = re.compile(r"^\s*((figure|fig\.|table|tableau|appendix|photo|plate|map|section|chapter)\b|\d+(\.\d+)*\.?\s+[A-Za-zÀ-ÿ])", re.I)
NUM_CELL = re.compile(r"^[\d.,\-–%<>()/ ]+$")
NUM_TOKEN = re.compile(r"[\d.,\-–%()/]+")
TOC_SHARE = 0.6
REPEATED_PAGES = 3
SHORT = 150
PARAGRAPH = 120


def norm(s: str | None) -> str:
    return re.sub(r"\s+", " ", unicodedata.normalize("NFKC", s or "")).strip().lower()


def table_number(s: str) -> str | None:
    m = NUM.match(s or "")
    return m.group(1).strip(".:-–").lower() if m else None


def toc_row(cells: list[str]) -> bool:
    """A contents line: entry text (dot leaders, or "Figure 4-1 ..." / "7.2 Geology ...") ending in a
    page number, with no other numeric cells and at most 3 numbers in all."""
    row: list[str] = []
    for c in (c.strip() for c in cells):
        if c and (not row or row[-1] != c):  # Docling repeats spanning cells
            row.append(c)
    if not row:
        return False
    joined = " ".join(row)
    tokens = LEADER.sub(" ", joined).rstrip(". ").split()
    if not tokens or not PAGE.match(tokens[-1]):
        return False
    if not (LEADER.search(joined) or ENTRY.match(joined)):
        return False
    body = [c for c in row[:-1] if not re.fullmatch(r"[.…\s]+", c)]
    numeric_cells = [c for c in body[1:] if NUM_CELL.match(c)]  # the first cell may be a section number
    numbers = [w for w in tokens if NUM_TOKEN.fullmatch(w) and re.search(r"\d", w)]
    return not numeric_cells and len(numbers) <= 3 and bool(re.search(r"[A-Za-zÀ-ÿ]{3,}", joined))


def is_toc(table: dict) -> bool:
    """At least 60% of the non-empty rows (3 or more) are contents lines."""
    rows = [[c.get("text", "") for c in r] for r in (table.get("data", {}).get("grid") or [])]
    rows = [r for r in rows if any(c.strip() for c in r)]
    return len(rows) >= 3 and sum(toc_row(r) for r in rows) / len(rows) >= TOC_SHARE


def pair_features(doc: dict, a: str, b: str, order: list[dict], pos: dict, texts: dict, repeated: set) -> dict:
    tabs = {t["self_ref"]: t for t in doc["tables"]}
    A, B = tabs[a], tabs[b]
    grid = lambda t: [[norm(c.get("text")) for c in r] for r in (t["data"].get("grid") or [])]
    ga, gb = grid(A), grid(B)
    pa, pb = A["prov"][-1]["page_no"], B["prov"][0]["page_no"]
    ba, bb = box(A["prov"][-1]["bbox"], page_height(doc, pa)), box(B["prov"][0]["bbox"], page_height(doc, pb))
    between = [it for it in order[pos[a] + 1 : pos[b]] if norm(it.get("text")) not in repeated]
    return {
        "cols_a": A["data"].get("num_cols", 0),
        "cols_b": B["data"].get("num_cols", 0),
        "first_a": ga[0] if ga else [],
        "first_b": gb[0] if gb else [],
        "cap_a": " ".join(texts.get(c["$ref"], "") for c in A.get("captions", [])),
        "cap_b": " ".join(texts.get(c["$ref"], "") for c in B.get("captions", [])),
        "space_below": 1 - ba[3] / page_height(doc, pa),
        "space_above": bb[1] / page_height(doc, pb),
        "between": [(it.get("label", ""), it.get("text", "")) for it in between],
    }


def rule(f: dict) -> tuple[str, str]:
    """('merge' | 'separate' | 'unclear', reason)"""
    between = f["between"]
    marker_texts = [f["cap_b"], *(t for _, t in between), " ".join(f["first_b"])]
    if any(CONT.search(t) for t in marker_texts if t and len(t) < SHORT):
        return "merge", "continued marker"
    titles = [t for t in [f["cap_b"], *(t for _, t in between if len(t) < 200)] if TITLE.match(t or "")]
    if titles:
        na, nb = table_number(f["cap_a"]), table_number(titles[0])
        if na and nb and na == nb:
            return "merge", f"same table number as A ({nb})"
        return "separate", f"B has its own title: {titles[0][:60]}"
    heads = [t for lab, t in between if lab in ("section_header", "title")]
    if heads:
        return "separate", f"heading between: {heads[0][:60]}"
    if any(lab == "text" and len(t) > PARAGRAPH for lab, t in between):
        return "separate", "paragraph between"
    same_cols = f["cols_a"] == f["cols_b"] and f["cols_a"] > 0
    if same_cols and any(f["first_a"]) and f["first_a"] == f["first_b"]:
        return "merge", "header row repeats"
    at_edges = f["space_below"] < 0.25 and f["space_above"] < 0.3
    if same_cols and at_edges and not between:
        return "merge", "same columns, A at page end, B at page top"
    why = []
    if f["cols_a"] == 0 or f["cols_b"] == 0:
        why.append("empty table")
    elif not same_cols:
        why.append(f"columns {f['cols_a']} vs {f['cols_b']}")
    if not at_edges:
        why.append(f"space below A {f['space_below']:.2f}, above B {f['space_above']:.2f}")
    if between:
        why.append(f"{len(between)} short item(s) between")
    return "unclear", "; ".join(why) or "no strong signal"


def flag(rule_ans: str, rule_why: str, sug: dict | None) -> str | None:
    """None if the pair can be decided automatically, otherwise why it needs a look."""
    if rule_ans == "unclear":
        return f"rule unclear ({rule_why})"
    if not sug:
        return f"no suggestion; rule says {rule_ans} ({rule_why})"
    sug_ans = "merge" if sug["merge"] else "separate"
    if sug_ans != rule_ans:
        return f"rule says {rule_ans} ({rule_why}), suggestion says {sug_ans}"
    if not sug.get("sure", True):
        return f"suggestion unsure; rule says {rule_ans} ({rule_why})"
    return None


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--data", type=Path, default=REPO / "benchmark_data")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    label_dir = a.data / "03_manual_refined" / "tables"
    counts = Counter()
    for doc, path in json_files(a.data / BASE_STAGE).items():
        lf = label_dir / f"{doc}.json"
        if not lf.exists():
            continue
        labels = json.loads(lf.read_text())
        base = json.loads(path.read_text())
        order = reading_order(base)
        pos = {it["self_ref"]: i for i, it in enumerate(order)}
        texts = {t["self_ref"]: t.get("text", "") for t in base["texts"]}
        pages_of = defaultdict(set)
        for t in base["texts"]:
            if t.get("prov"):
                pages_of[norm(t.get("text"))].add(t["prov"][0]["page_no"])
        repeated = {k for k, v in pages_of.items() if k and len(v) >= REPEATED_PAGES}
        tables = {t["self_ref"]: t for t in base["tables"]}
        for p in labels["pairs"]:
            ans, why = rule(pair_features(base, p["a"], p["b"], order, pos, texts, repeated))
            p["rule"] = {"merge": None if ans == "unclear" else ans == "merge", "why": why}
            toc = is_toc(tables[p["a"]]) and is_toc(tables[p["b"]])
            if toc:
                p["toc"] = True
            else:
                p.pop("toc", None)
            if p.get("source") == "manual":
                counts["manual (kept)"] += 1
                continue
            sug = p.get("suggestion")
            reason = flag(ans, why, sug)
            p.pop("auto_why", None)
            if toc and sug:
                p.update(merge=bool(sug["merge"]), source="auto", auto_why="table of contents: suggestion accepted")
                p.pop("flag", None)
                counts["auto toc"] += 1
            elif reason is None:
                p.update(merge=ans == "merge", source="auto", auto_why=f"rule and suggestion agree ({why})")
                p.pop("flag", None)
                counts[f"auto {ans}"] += 1
            else:
                p.update(merge=None, flag=reason)
                p.pop("source", None)
                counts["flagged"] += 1
        del base
        gc.collect()
        if not a.dry_run:
            lf.write_text(json.dumps(labels, indent=1, ensure_ascii=False) + "\n")
    for k, v in sorted(counts.items()):
        print(f"{k:16} {v}")


if __name__ == "__main__":
    main()
