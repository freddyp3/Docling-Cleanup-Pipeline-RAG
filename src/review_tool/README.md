# Review tool

Side-by-side tool for building the `03_manual_refined` ground truth (figures + captions). The PDF is shown next to the parsed output, with the current picture and its caption highlighted.

## Run

From the repo root:

```bash
conda env create -f environment.yml   # once
conda activate docling-cleanup
python -m src.review_tool serve
```

Then open http://127.0.0.1:8765. For table merging only: `python -m src.review_tool serve --tables` (shows just the [Data tables](#data-tables) tab). The first start builds a cache in `benchmark_data/.review_cache/` (about 15 s, about 520 MB). It's rebuilt automatically when a `02_post_processed` file changes.

Other commands:

```bash
python -m src.review_tool diff      # writes 03_manual_refined/DIFF.md
python -m src.review_tool export    # writes 03_manual_refined/docling/<doc>.json
```

Options: `--data DIR` (default `benchmark_data`); for `serve`: `--port`, `--max-distance` (grouping strictness, default 5 bits), `--max-shift` (how far apart group members' centres may be, default 0.05 = 5% of the page width and height); for `export`: `--all` (also export docs you haven't touched).

## Review flow

There are two ways to review, plus a Checks tab for double-checking picked lists (see [Checks](#checks)) and a Cover pages tab for the logo keyword list (see [Cover pages](#cover-pages)). Both write the same annotation files, so you can mix them.

- **By document** (file by file, page by page): see the next section.
- **By task** across all docs: tabs 1–3 below.

1. **Furniture groups.** Pictures from all 50 docs that look the same and sit in the same place on the page are grouped (dHash at most 5 of 64 bits different, aspect ratio within 15%, centres within 5% of the page width and height). So a cover logo is not grouped with the same logo in the page header. Decide once per group:
   - `1` logo · `2` header/footer · `3` decorative · `4` other · `0` not furniture.
   - Rule for overlaps: a logo inside a repeating header/footer is `header/footer`.
   - A picture that doesn't belong in its group: click ✕. It's pulled out, its decision is cleared, and it shows up as its own group.
2. **Figures & captions.** Every picture marked "not furniture," one at a time.
   - Has a caption: `c` correct, `x` incorrect.
   - No caption: `i` no caption is right, `m` caption missing.
   - Actually furniture: `1`–`4` (pulls it out of its group).
   - `n` writes a note (why something changed). Notes go into the diff.
3. **Fix queue.** Everything marked incorrect or missing. Click text boxes on the PDF to add or remove them as the caption (orange = looks like a caption, grey = other text). `[` `]` change page for captions on another page. `Enter` saves.
   - The **Verdict** filter shows only incorrect or only missing captions. With Status "To fix" and Verdict "Incorrect" you get just the open incorrect ones.
   - On an incorrect caption, `c` says 02's caption was right after all (verdict back to correct).
   - **Typed caption**: for caption text you can't click because Docling has no text item for it (it dropped the text, merged it with other text, or OCR garbled it). Type it in the box, then `Enter`. It's saved as `caption_text` next to any clicked captions. The By document tab has the same box.

Other keys: `j`/`k` or arrows for next/previous, `b` back to the item's page, `-`/`=` zoom, `?` help.

`z` undoes the most recent change (a group decision, a caption verdict, a caption fix, a ✕ wrong group, or a note). Press it again to go further back, one change per press. The undo history only lasts until the server stops.

Every decision saves right away, so you can stop at any point.

## By document

One document at a time, one page at a time. Three panes:

1. **PDF page** with boxes: the selected picture, its caption (green), other pictures (dashed), other text (click one to add or remove it as the caption).
2. **Images**: every picture Docling extracted from this page, with what 02 says (body or furniture) and your decision. Under the list: the buttons, caption and note for the selected picture.
3. **Docling body**: the items on this page in Docling reading order, with their label. Furniture (page headers/footers, furniture pictures) is grey. Captions and text inside a figure are indented under it. The selected picture and its caption are highlighted.

The bar on top has the document picker (pages checked / pages with pictures), the page number (type a number to jump), and the progress for this document. The tool remembers the page you were on in each document.

**02 is the starting point.** A picture you haven't decided shows 02's layer and 02's caption as "02 default". Nothing is saved until you decide or accept.

- `a` **Accept 02 for this page.** For every picture on the page without a decision: a 02 body picture is saved as not furniture, with caption verdict correct (it has a caption) or intended (it has none). It only fills in what is missing and never overwrites. One `z` undoes the whole page.
  - 02 has no furniture categories. A 02 furniture picture is only accepted if its group already has one category (then it gets that one). Otherwise it stays undecided and needs `1`–`4`.
- `1`–`4`, `0`: furniture category / not furniture, for the selected picture only.
- `g`: give the selected picture's furniture decision to its whole group ("same as N others in group gX"). Without `g`, the others are not touched. In tab 1 such a group shows as partial/mixed until you decide it there or with `g`.
- `c`/`x`, `i`/`m`: caption verdicts, as in tab 2. They only work on a figure; on furniture press `0` first.
- Click text boxes, then `Enter`: saves the caption fix. If there was no verdict yet it is set to incorrect (02 had a caption) or missing (it had none), so the picture also shows up as fixed in tab 3.
- `n` note, `z` undo, `j`/`k` next/previous picture on the page.
- `[` previous page. `]` next page that still has an undecided picture (pages that are checked or have no pictures are skipped; type a page number to go to one). The ◀ ▶ buttons above the PDF only move the PDF (for a caption on another page); `b` goes back.

A page is **checked** when every picture on it has a decision: a furniture category, or not furniture plus a caption verdict. Pages without pictures count as checked.

## Checks

Lists of pictures to double-check, picked by a script rather than by hand. Make or refresh them with:

```bash
python scripts/make_checklists.py
```

| List | What's in it |
|---|---|
| Dev: labelled other | Every dev picture labelled other (mostly signatures) |
| Dev: draft signature rule errors | Dev pictures the draft signature rule gets wrong: false positives and misses, each with the reason |

Pick a list in the **List** filter. Each item shows why it's on the list and your current label.

- `y`: the label is right.
- `1`–`4`, `0`: change the label (pulls the picture out of its group, as in the other tabs). A picture changed to not furniture then shows up in Figures & captions for its caption verdict.
- `n` note, `z` undo.

Both `y` and a label change mark the picture **checked** (`label_checked` in its annotation). Status **Unchecked** hides the ones you've done. Since the flag is on the picture, a picture in two lists is checked in both, and refreshing a list keeps it.

List files: `03_manual_refined/checks/<name>.json`, as `{"title", "description", "items": [{"doc", "ref", "kind", "why"}]}`.

## Cover pages

The first pages of each **dev** document, for building the logo keyword list for figure filtering. Dev comes from `splits.json` next to the data folder (the repo root for the default `--data`); without it, every document is listed.

- **List:** one row per page, with the first logo on it and how many pictures on the page you labelled logo. Filters: first 1, 2, 3 or 5 pages, and reviewed or not.
- **Middle:** the page's Docling items in reading order. Logos are blue, text with a keyword is green with the keyword marked.
- **PDF:** logos boxed in blue, other pictures dashed, text with a keyword in green.
- **Keywords** (under the list): type one and press `Enter`, ✕ removes it. Matching is whole words, any case ("dated" doesn't match inside "Updated"). Clicking a text line in the middle copies it into the box, to trim down to the keyword.
- `y` marks the page reviewed and goes to the next one. On a reviewed page, `y` marks it not reviewed.

Keywords and reviewed pages are saved in `03_manual_refined/logo_keywords.json`, as `{"keywords": [...], "reviewed": {"<doc>": [pages]}}`. `z` doesn't undo keyword edits or review marks.

## Data tables

Ground truth for the table-merging benchmark. Docling parses each page on its own, so a table that runs over a page break becomes two tables. Each item is a **candidate pair**: table A, the last table in reading order on page p, and table B, the next table, starting on page p + 1 (`candidate_pairs` in `src/benchmark/tables.py`). Tables listed in `03_manual_refined/tables_not_data.json` (not data tables: tables of contents, glossaries, ...) are skipped. Decide whether B continues A.

- **PDF pane:** both pages stacked, scrolled to the page break. A is boxed blue, B orange, other tables on the two pages dashed. `-`/`=` zoom, `b` scrolls back to the page break.
- **Middle:** A's rows × cols, caption, first and last rows; the body items between A and B; B's caption and first rows; the suggestion, if any.
- `m` merge (B continues A) · `s` separate · `y` accept the suggestion · `n` note · `z` undo.
- Filters: split, status (to review, decided by you, auto-decided, merge, separate), suggestion (merge, separate, unsure, disagrees with your decision), document.

**Rule and flags:** `python scripts/flag_table_pairs.py` runs a deterministic rule on every pair (continued marker, B's own table title, heading or paragraph between, repeated header row, column count and position on the page; see the script's docstring). Where the rule and a sure suggestion agree, the pair is decided automatically (`source: "auto"`). The rest get a `flag` with the reason and stay undecided, so Status **To review (flagged)** lists exactly what needs a look. Pairs where both tables look like a table of contents (or a list of figures / tables) are decided from the suggestion whatever the rule says, and carry `toc: true` (Status **Table of contents**). Your own decisions (`source: "manual"`) are never touched. Status **Auto-decided** lists the automatic ones, to spot-check.

The **suggestion** is a pre-label (from `scripts/make_table_labels.py --labels`, e.g. from a language model). It's only shown; nothing counts until you decide. The benchmark refuses to run while a pair of a scored doc has no decision.

Decisions are saved in `03_manual_refined/tables/<doc>.json`, one row per candidate pair: `a`, `b`, `page_a`, `page_b`, `merge` (true / false / null), `source` (`manual` or `auto`), `updated`, `note`, `suggestion`, `rule`, `flag`, `toc`, `auto_why`. The pairs come from `python scripts/make_table_labels.py`, and the tab writes the same rows. A table cache is kept in `.review_cache/tables/`.

## Output

`benchmark_data/03_manual_refined/`

- `checks/<name>.json`: checklists for the Checks tab (made by `scripts/make_checklists.py`).
- `logo_keywords.json`: the Cover pages tab's keyword list and reviewed pages.
- `tables/<doc>.json`: table-merging decisions, one row per candidate pair (see [Data tables](#data-tables)).
- `annotations/<doc>.json`: your decisions, one small file per doc. This is the source of truth. Pictures you haven't touched aren't in it (in the diff and export they keep their 02 values). Format in `store.py`.
- `DIFF.md`: every change from 02, with your notes (`diff` command).
- `docling/<doc>.json`: 02 with your decisions applied, as full DoclingDocuments (`export` command). Furniture gets `content_layer: "furniture"` plus a classification annotation with the category (`provenance: "03_manual_refined"`). Fixed captions replace the 02 captions; a typed caption is added as a new `caption` text item (no provenance) under the picture.

## Tests

```bash
python -m pytest tests
```
