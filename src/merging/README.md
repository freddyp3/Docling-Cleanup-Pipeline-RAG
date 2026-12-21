# Table merging v1

Docling reads one page at a time, so a table that runs over a page break comes out as separate tables, one per page. This joins them: for every candidate pair (A ends on page p, B is the next data table in reading order and starts on page p + 1), one logistic regression decides merge or separate, and the merged pieces become one table in a copy of the `02_post_processed` JSON.

From the repo root, in the conda env (`conda activate docling-cleanup`). Common options: `--data DIR` (default `benchmark_data`), `--splits FILE` (default `splits.json`).

## Commands

```bash
python -m src.merging features --split dev      # one row per candidate pair -> <data>/features/tables_dev_features.csv
python -m src.merging tune --split dev          # threshold sweep -> <data>/features/merge_tuning/tuning_dev.csv
python -m src.merging train --split dev         # final model, fitted on all of dev -> models/merge_v1.json
python -m src.merging run --split dev           # leave-one-company-out predictions -> <data>/06_merge_v1/
python -m src.merging run --split test          # final model on test -> <data>/06_merge_v1/
python -m src.merging view --split dev --only-different-columns --out view.html    # before / after, side by side
python -m src.benchmark tables --split dev --decided-only --stage 02_post_processed --stage 06_merge_v1
```

| Subcommand | What it does |
|---|---|
| `features` | Every candidate pair of the split: ids, label (from `03_manual_refined/tables`, for analysis only) and every feature. |
| `tune` | Sweeps `merge_min` x `keep_below` on the dev leave-one-company-out probabilities and prints pair TP/FP/FN/P/R/F1 and `pass_on`. Dev only. It doesn't change the thresholds. |
| `train` | Fits the final model on all of dev and saves it to `models/merge_v1.json` in the repo (with another `--data` folder: `<data>/models/`). |
| `run` | `--split dev`: leave-one-company-out (each doc scored by a model trained without its company; companies that file the same report are one group, as in figure filtering). `--split test`: does what `train` does, then applies the model to test. Writes one merged JSON per doc to `--out` (default `<data>/06_merge_v1`) and `merge_v1_predictions.csv` (rows of docs not in this run are kept, so dev and test runs share the file). Prints the pair scores and how many merged tables come from pieces with different column counts. |
| `view` | One HTML page that shows merged tables next to the pieces Docling found (see below). |

Candidate pairs come from `candidate_pairs(doc, skip)` in `src/benchmark/tables.py`, with `skip` = the doc's tables in `03_manual_refined/tables_not_data.json` (tables of contents, glossaries, non-tables), so they are the same pairs the benchmark scores.

## Features

Pair = A (ends on page p) and B (starts on p + 1). Conditional features are 0 when they don't apply. Dev counts: 1,086 decided pairs, 590 merge / 496 separate.

| # | Feature | What it measures | Value | Applies when | Dev merge | Dev separate | Why it was added or changed |
|---|---|---|---|---|---|---|---|
| 1 | `num_same` | A's and B's "Table N" numbers are equal | 0/1 | both have a number | 17 | 2 | |
| 2 | `num_diff` | A's and B's numbers differ | 0/1 | both have a number | 1 | 405 | |
| 3 | `num_b_only` | B has a number, A doesn't | 0/1 | B has a number | 0 | 56 | |
| – | 1-3 all 0 = B has no title | | | | 572 | 33 | |
| 4 | `hdr_match` | Header-row words of A and B are equal (cells joined) | 0/1 | both have header rows | 473 | 41 | Docling splits header text into cells differently on each page ("Year Company" vs "Year" + "Company") |
| 5 | `hdr_mismatch` | Header-row words differ | 0/1 | both have header rows | 89 | 374 | Weak: Docling often flags B's first data row as a header when the report doesn't repeat it |
| 6 | `col_ratio` | Smaller column count / larger | 0-1 | both non-empty | median 1.0 | median 0.67 | Soft instead of "same count": all 73 dev merges with different counts were Docling column errors (off by 1-2) |
| 7 | `any_empty` | A or B has 0 rows (scanned page) | 0/1 | always | 15 | 59 | Tells the model 4-6 are missing |
| 8 | `heading_between` | A section heading between A and B | 0/1 | always | 2 | 315 | |
| 9 | `paragraph_between` | Body text over 120 characters between A and B | 0/1 | always | 0 | 365 | |
| 10 | `n_between` | Items between A and B (running headers / footers and A's and B's own captions not counted) | count | always | median 0 | median 4 | |
| 11 | `space_below_a` | Empty space below A on page p (share of page height) | 0-1 | always | median 0.11 | median 0.37 | |
| 12 | `space_above_b` | Empty space above B on page p + 1 | 0-1 | always | median 0.09 | median 0.20 | |
| 13 | `aligned` | Same left / right edges (within 3 % of page width) | 0/1 | always | 588 | 289 | Works one way: not aligned = separate |

**Table titles.** A table's title is the first text that starts with `Table` / `TABLE` / `Tableau` / `Tab.` and a number containing a digit (`4-1`, `10.2`, `A-1`, `APPENDIX H.1`; `Table name ...` is not one), looked for in: its own captions, the 2 reading-order items before it that are not another table's caption (A's caption follows A in reading order, so B must not take it), and its own first grid row (Docling sometimes puts the title inside the table). Numbers are compared with separators unified (`10.2` = `10-2` = `10--2`), case ignored.

Text repeated on 3 or more pages counts as a running header / footer and is ignored in 8-10.

A list-of-tables signal was also tried and dropped: see [the write-up](../../docs/table_merging.md).

## Model

- `StandardScaler`, then scikit-learn `LogisticRegression` (L2, `C=1.0`, `class_weight="balanced"`, `max_iter=1000`) on the decided pairs of the training docs.
- Saved as JSON (no pickle): scaler mean / scale, coefficients, intercept, features, thresholds, training docs, plus `baseline` and `raw_weights` (the weight per raw unit: the logit change when a feature goes from 0 to 1). Prediction uses numpy only.
- **Decision:** p = probability of merge. `p >= merge_min` (0.5) -> merge; `keep_below` (0.3) <= p < 0.5 -> `pass_on` (not merged, marked in the CSV); below -> separate. Thresholds are `THRESHOLDS` in `model.py`; the dev sweep showed F1 is flat around them, so they weren't tuned.
- **Evidence breakdown** (in the predictions CSV): each feature's contribution = raw weight x raw value, so an absent feature contributes 0. `evidence_same` = sum of the positive contributions, `evidence_diff` = sum of the negative ones (as a positive number), `top_same` / `top_diff` = the 3 biggest on each side. logit(p) = baseline + evidence_same - evidence_diff.

## Output format

A copy of the `02_post_processed` JSON (`indent=2`). For each merged chain of pieces, the first piece's table:

- `prov`: every piece's provs, in order (Docling's convention for an item that spans pages; this is what the benchmark reads);
- `data`: the rows of every piece appended. A later piece's header rows are dropped when their words equal the first piece's header words. `num_cols` is the widest piece; narrower rows are padded with empty cells. Cell bboxes stay in their own page's coordinates;
- `children` (and `footnotes`, `references`): the later pieces' ones move to the merged table. A later piece's own caption (8 on dev) stays in the document as a child of the merged table; `captions` keeps only the first piece's;
- `annotations`: one note in Docling's own format for free-form notes (`"kind": "misc"`) that says how the table was joined.

The later pieces are removed from `tables` and from their parent's `children`, and every `#/tables/N` reference in the document is renumbered. Text, picture and other refs don't change. With no merges the output equals the input.

`merge_v1_predictions.csv`: one row per candidate pair: ids, label, `p_merge`, `decision` (merge / separate / pass_on), the evidence columns and every feature.

### The merge note, and pieces with different column counts

```json
{"kind": "misc", "content": {"merge_v1": {
  "pages": [130, 131, 132, 133, 134, 135, 136, 137, 138], "rows": [11, 11, 17, 15, 13, 13, 15, 12, 9],
  "cols": [5, 5, 4, 5, 4, 5, 5, 5, 5], "columns_differ": true}}}
```

One number per piece: `pages` = the page it starts on, `rows` = the rows it gave to the merged table (without a dropped header), `cols` = its own column count. `columns_differ` is true when the column counts are not all the same. `merge_note(table)` in `apply.py` reads it. docling-core prints the note as text above the table when it exports to Markdown, so the pipeline (`src/pipeline`) leaves it out and reports these tables instead.

**Why the flag matters.** Docling sometimes reads two columns as one (or splits one in two), so two pages of the same table can have different column counts. The merge doesn't try to repair that. The widest piece sets the width, and rows from a narrower piece are filled with empty cells on the right. So some of their values can sit under the wrong header.

Example (made-up values). On the second page Docling read "Year" and "Company" as one column, so every later value of that page sits one column too far left:

| Row from | Year | Company | Work | Records | References |
|---|---|---|---|---|---|
| first page, 5 columns | 1946 | Example Mines | Drilling | 12 holes | R-101 |
| second page, 4 columns | 1957 Survey Office | Mapping | 3 maps | R-102 | *(empty cell, filled in)* |

On dev 30 of the 239 merged tables have the flag (one of them only because its second piece is empty: 0 rows, 0 columns). It is also a good place to look for wrong merges: 11 of the 12 wrong merges on dev are inside a flagged table (8 of them in one report).

## Side-by-side view

```bash
python -m src.merging view --split dev --doc NAME --pages 131-132 --out view.html                         # one table
python -m src.merging view --split dev --only-different-columns --out different_columns.html           # all 30 flagged tables
```

One HTML file without libraries; double-click it to open. Left: the pieces as Docling extracted them, with page number and size. Right: the merged table. A row has the colour of the page it came from, a dark line marks every join, a repeated header that was dropped is crossed out, and filled-in empty cells are hatched. Only the first and last 2 rows of each piece are shown (and the first and last 3 columns of a table with more than 8), so every join is visible.

| Option | |
|---|---|
| `--stage DIR` | stage folder (default `06_merge_v1`) |
| `--doc TEXT` | only docs with this text in their name |
| `--pages A-B` | only tables on these pages; their pieces on other pages are folded to one line |
| `--only-different-columns` | only tables with the `columns_differ` flag |
| `--limit N` | stop after N merged tables |

## Code

| File | |
|---|---|
| `features.py` | title lookup, header words, the 13 pair features, `doc_rows` |
| `model.py` | rows with labels, fit, JSON model, cross-validation, decisions, evidence, chains |
| `apply.py` | merging chains into the JSON, the merge note, `merge_doc` (one document from start to end) |
| `view.py` | the side-by-side HTML page |
| `__main__.py` | CLI |

Tests: `tests/test_merging.py`, `tests/test_merging_view.py`.
