"""Side-by-side view of merged tables: one HTML file, no libraries, opens by double-clicking.

Left: the pieces as Docling extracted them (02_post_processed), one per page. Right: the merged table of a stage.
  row colour   the page a row came from
  crossed out  a repeated header row, dropped when merging
  hatched      an empty cell filled in because that page had fewer columns
  ⋯            rows or columns left out. The first and last rows of every piece are shown, so every join is visible.
"""

from __future__ import annotations

import gc
import json
import re
from collections.abc import Iterator
from dataclasses import dataclass
from html import escape
from itertools import groupby, islice
from pathlib import Path

from src.benchmark.tables import BASE_STAGE, json_files, nfc

from .apply import merge_note, repeated_header
from .features import DocIndex

KEEP_ROWS = 2  # rows shown at the start and at the end of each piece
MAX_COLS, FIRST_COLS, LAST_COLS = 8, 3, 3  # a table wider than MAX_COLS shows only its first and last columns
PAGE_COLOURS = [("#1d5fa6", "#dcebfa"), ("#b4540a", "#fde6cf"), ("#2f7d32", "#def0de")]  # (strong, light), in turn


@dataclass
class Piece:
    """One page's part of a merged table."""

    page: int
    data: dict  # rows and columns as Docling extracted them
    dropped: set[int]  # its repeated header rows
    start: int  # the row of the merged table where its rows begin
    folded: bool  # on a page that --pages left out
    colour: str  # CSS variables for its page colour

    @property
    def kept(self) -> list[int]:
        """Its rows that went into the merged table."""
        return [r for r in range(self.data["num_rows"]) if r not in self.dropped]

    def shown(self) -> tuple[list[int], int, list[int]]:
        """(first rows to show, number of rows left out, last rows to show)"""
        kept = self.kept
        if self.folded:  # nothing, except the merged table's own header
            header = [r for r in kept if self.start == 0 and any(c["column_header"] for c in self.data["grid"][r])]
            return header, len(kept) - len(header), []
        if len(kept) <= 2 * KEEP_ROWS + 1:
            return kept, 0, []
        return kept[:KEEP_ROWS], len(kept) - 2 * KEEP_ROWS, kept[-KEEP_ROWS:]


# ---------- which tables, which pieces ----------


def short_name(doc: str) -> str:
    """'report-13'
    -> 'Example Corp. 01022023'"""
    m = re.match(r"\d+_(.+)_\(\d+\)_(\d{8})", doc)
    if not m:
        return doc
    name = m[1].replace("_", " ")
    half = name[:len(name) // 2]  # the company name is usually there twice
    return f"{half if name == f'{half} {half}' else name} {m[2]}"


def pieces_of(merged: dict, base_tables: dict, pages: range | None, where: str) -> list[Piece]:
    """The pieces of a merged table, found by page and box: it keeps the prov of every piece."""
    tables = [base_tables[prov_key(p)] for p in merged["prov"]]
    out: list[Piece] = []
    for k, t in enumerate(tables):
        page = t["prov"][0]["page_no"]
        strong, light = PAGE_COLOURS[k % len(PAGE_COLOURS)]
        out.append(Piece(page, t["data"], repeated_header(tables[0], t) if k else set(),
                         out[-1].start + len(out[-1].kept) if k else 0, pages is not None and page not in pages,
                         f"--strong:{strong};--light:{light}"))
    if [len(p.kept) for p in out] != merge_note(merged)["rows"]:
        raise SystemExit(f"{where}: the rows don't match {BASE_STAGE}; was this stage made from it?")
    return out


def prov_key(p: dict) -> tuple:
    return (p["page_no"], *(p["bbox"][k] for k in "ltrb"))


def cards(data_dir: Path, stage: str, docs: list[str], doc_text: str, pages: range | None,
          only_different: bool) -> Iterator[str]:
    """One HTML block per merged table. One document in memory at a time."""
    base_files, stage_files = json_files(data_dir / BASE_STAGE), json_files(data_dir / stage)
    for doc in docs:
        if nfc(doc_text).lower() not in doc.lower():
            continue
        if doc not in stage_files:
            raise SystemExit(f"missing file: {data_dir / stage / doc}.json")
        base, out = json.loads(base_files[doc].read_text()), json.loads(stage_files[doc].read_text())
        index = DocIndex(base)
        base_tables = {prov_key(p): t for t in base["tables"] for p in t["prov"]}
        for t in out["tables"]:
            note = merge_note(t)
            if note is None or (only_different and not note["columns_differ"]):
                continue
            if pages is not None and not set(pages) & set(note["pages"]):
                continue
            title = index.title(base_tables[prov_key(t["prov"][0])]["self_ref"])[1]
            pieces = pieces_of(t, base_tables, pages, f"{doc} {t['self_ref']}")
            yield card(short_name(doc), title or "Table without a title", t, pieces)
        del base, out, index, base_tables
        gc.collect()


# ---------- HTML ----------


def shown_cols(n: int) -> list[int | None]:
    """Column numbers to show; None stands for the left-out middle of a wide table."""
    return list(range(n)) if n <= MAX_COLS else [*range(FIRST_COLS), None, *range(n - LAST_COLS, n)]


def row_cells(row: list[dict], own_cols: int) -> str:
    """One row as table cells. own_cols: how many columns the row's page had; the cells after those were filled in."""

    def start(j: int | None) -> int | None:
        """Where the cell shown in column j starts. Equal for neighbours = one cell that spans them."""
        if j is None:  # a cell can also span the whole left-out middle
            a, b = row[FIRST_COLS - 1]["start_col_offset_idx"], row[-LAST_COLS]["start_col_offset_idx"]
            return a if a == b else None
        return row[j]["start_col_offset_idx"]

    out = []
    for at, group in groupby(shown_cols(len(row)), key=start):
        span = len(list(group))
        cell = None if at is None else row[at]
        text = escape("⋯" if cell is None else cell["text"])
        tag = "th" if cell and cell["column_header"] else "td"
        filled = ' class="filled"' if (FIRST_COLS if at is None else at) >= own_cols else ""
        out.append(f'<{tag} colspan="{span}"{filled} title="{text}"><div>{text}</div></{tag}>')
    return "".join(out)


def count(n: int, word: str) -> str:
    return f"{n} {word}{'' if n == 1 else 's'}"


def page_names(pieces: list[Piece]) -> str:
    first, last = pieces[0].page, pieces[-1].page
    return f"page {first}" if first == last else f"pages {first}–{last}"


def before(pieces: list[Piece]) -> str:
    """Left side: one box per piece, with its page number and size."""
    out = []
    for folded, group in groupby(pieces, key=lambda p: p.folded):
        group = list(group)
        if folded:
            out.append(f'<div class="fold">⋯ {count(len(group), "more table")} on {page_names(group)} ⋯</div>')
            continue
        for p in group:
            first, hidden, last = p.shown()
            n_cols = p.data["num_cols"]
            rows = [f'<tr{" class=dropped" if r in p.dropped else ""}>{row_cells(p.data["grid"][r], n_cols)}</tr>'
                    for r in [*sorted(p.dropped | set(first)), *last]]
            if hidden:
                gap = f'<tr><td class="gap" colspan="{len(shown_cols(n_cols))}">⋯ {count(hidden, "row")} ⋯</td></tr>'
                rows.insert(len(rows) - len(last), gap)
            size = f'{count(p.data["num_rows"], "row")} × {count(n_cols, "column")}'
            out.append(f'<div class="piece" style="{p.colour}"><div class="bar"><b>Page {p.page}</b><span>{size}</span></div>'
                       f'<table>{"".join(rows)}</table></div>')
    return '<div class="break">page break</div>'.join(out)


def after(merged: dict, pieces: list[Piece]) -> str:
    """Right side: the merged table. A dark line marks every join."""
    grid, width = merged["data"]["grid"], len(shown_cols(merged["data"]["num_cols"])) + 1  # + 1: the page label
    out = []
    for folded, group in groupby(pieces, key=lambda p: p.folded):
        group = list(group)
        for p in group[:1] if folded else group:
            first, hidden, last = p.shown()
            if folded:  # one line for all of them
                hidden += sum(len(q.kept) for q in group[1:])
            where = {r: p.start + i for i, r in enumerate(p.kept)}  # row of the piece -> row of the merged table
            own = p.data["num_cols"]
            rows = [row_cells(grid[where[r]], own) for r in first]
            if hidden:
                source = f" from {page_names(group)}" if folded else ""
                rows.append(f'<td class="gap" colspan="{width - 1}">⋯ {count(hidden, "row")}{source} ⋯</td>')
            if not p.kept:
                rows.append(f'<td class="gap" colspan="{width - 1}">no rows found on page {p.page}</td>')
            rows += [row_cells(grid[where[r]], own) for r in last]
            label = f'<th class="page" rowspan="{len(rows)}"><div>{"" if folded or not p.kept else f"page {p.page}"}</div></th>'
            if out:
                join = f"joined here: page {p.page} continues the table"
                out.append(f'<tbody><tr class="join"><td colspan="{width}">{join}</td></tr></tbody>')
            out.append(f'<tbody style="{p.colour}"><tr>{label}{"</tr><tr>".join(rows)}</tr></tbody>')
    return f'<table class="merged">{"".join(out)}</table>'


def card(doc: str, title: str, merged: dict, pieces: list[Piece]) -> str:
    data, cols = merged["data"], merge_note(merged)["cols"]
    badge = f'<span class="badge">Columns differ: {min(cols)} to {max(cols)}</span>' if len(set(cols)) > 1 else ""
    return f"""<section>
<h2>{escape(title)}{badge}</h2><p>{escape(doc)}, {page_names(pieces)}</p>
<div class="sides"><div><h3>Before: {len(pieces)} separate tables</h3>{before(pieces)}</div>
<div><h3>After: 1 table, {count(data["num_rows"], "row")} × {count(data["num_cols"], "column")}</h3>
{after(merged, pieces)}</div></div>
</section>"""


CSS = """
body { margin: 0; padding: 16px 32px 60px; background: #fff; color: #222;
  font: 17px/1.3 Calibri, "Segoe UI", Helvetica, Arial, sans-serif; }
h1, h2 { font-family: Cambria, Georgia, serif; margin: 0; }
h1 { font-size: 28px; } h2 { font-size: 25px; } h3 { font-size: 21px; margin: 0 0 8px; }
p { margin: 2px 0 12px; color: #555; font-size: 18px; }
h1 span { font: 18px Calibri, Helvetica, Arial, sans-serif; color: #555; margin-left: 14px; }
section { border-top: 3px solid #222; padding-top: 12px; margin: 14px 0 44px; }
.legend { display: flex; flex-wrap: wrap; gap: 6px 32px; margin-top: 8px; }
.legend i { display: inline-block; width: 34px; height: 20px; border: 1px solid #999; vertical-align: -4px; margin-right: 8px; }
.badge { font: bold 18px Calibri, Helvetica, Arial, sans-serif; background: #c62828; color: #fff; border-radius: 6px;
  padding: 4px 12px; margin-left: 16px; white-space: nowrap; vertical-align: 3px; }
.sides { display: grid; grid-template-columns: 1fr 1fr; gap: 40px; align-items: start; }
.sides > div { min-width: 0; overflow-x: auto; }
table { border-collapse: collapse; width: 100%; }
td, th { border: 1px solid #b5b5b5; padding: 4px 7px; text-align: left; vertical-align: top; background: var(--light); }
td > div, th > div { display: -webkit-box; -webkit-box-orient: vertical; -webkit-line-clamp: 2; overflow: hidden; }
.piece { border: 2px solid var(--strong); }
.bar { display: flex; justify-content: space-between; background: var(--strong); color: #fff; padding: 3px 10px; font-size: 19px; }
.break { display: flex; align-items: center; gap: 12px; color: #777; font-size: 16px; }
.break::before, .break::after { content: ""; flex: 1; border-top: 2px dashed #999; }
.fold { text-align: center; border: 1px solid #bbb; color: #555; padding: 4px; font-size: 16px; }
.gap { text-align: center; color: #555; background: #fff; }
.dropped td, .dropped th { background: #eee; color: #888; text-decoration: line-through #c62828 2px; }
.filled { min-width: 24px; background: repeating-linear-gradient(45deg, #fff 0 5px, #8a8a8a 5px 7px); }
.merged { border: 4px solid #222; }
.join td { background: #222; color: #fff; font-weight: bold; text-align: center; border-color: #222; padding: 3px; }
th.page { background: var(--strong); color: #fff; width: 22px; padding: 4px 2px; text-align: center; vertical-align: middle; }
th.page div { display: inline-block; writing-mode: vertical-rl; transform: rotate(180deg); white-space: nowrap; }
"""

LEGEND = """<div class="legend">
<span><i style="background:#dcebfa"></i><i style="background:#fde6cf"></i>colour = the page a row came from</span>
<span><i style="background:#eee"></i><span style="text-decoration:line-through #c62828 2px">crossed out</span> = repeated header, dropped</span>
<span><i class="filled"></i>hatched = empty cell filled in, that page had fewer columns</span>
<span>⋯ = not shown here</span></div>"""


def build(data_dir: Path, stage: str, docs: list[str], out: Path, doc_text: str = "", pages: range | None = None,
          only_different: bool = False, limit: int | None = None) -> int:
    """Write the HTML file. Returns the number of merged tables in it."""
    blocks = list(islice(cards(data_dir, stage, docs, doc_text, pages, only_different), limit))
    if not blocks:
        raise SystemExit("no merged table fits these options")
    what = " from pieces with different column counts" if only_different else ""
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><title>Table merging: before and after</title>
<style>{CSS}</style></head><body>
<h1>Table merging: before and after<span>{count(len(blocks), "merged table")}{what}</span></h1>
{LEGEND}
{"".join(blocks)}
</body></html>
""")
    return len(blocks)
