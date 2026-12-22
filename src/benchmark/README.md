# Benchmarks

Scores pipeline stages against the `03_manual_refined` ground truth from the review tool.

## Data

The reports and labels aren't in this repo. The commands expect them in `benchmark_data/` (or `--data DIR`), one file per document with the same name in every folder, and the split in `splits.json`:

| Folder | Contents |
|---|---|
| `00_source_pdfs/`, `01_raw_docling/`, `02_post_processed/` | the PDFs, Docling's output, and the version of it that the labels refer to |
| `03_manual_refined/` | the labels, made with the [review tool](../review_tool/README.md): `annotations/` (figures, captions), `tables/` and `tables_not_data.json` (table pairs) |
| `04_...` to `07_pipeline/` | the output of each method, written by its own command |

A document name starts with a company id and `_`, so that all reports of a company are on the same side of the split.

## Figure filtering

From the repo root, in the conda env:

```bash
conda env create -f environment.yml   # once
conda activate docling-cleanup
python -m src.benchmark figures --split dev
```

Scores `01_raw_docling` and `02_post_processed` by default. To add your method's output (a folder of DoclingDocument JSONs, one per doc):

```bash
python -m src.benchmark figures --split dev --stage 01_raw_docling --stage 02_post_processed --stage /path/to/my_method
```

Options:

| Option | Default | |
|---|---|---|
| `--split` | `dev` | `dev`, `test` or `all`, from `splits.json` |
| `--stage DIR` | `01_raw_docling`, `02_post_processed` | Repeatable. Relative to `--data`, or absolute |
| `--data` | `benchmark_data` | |
| `--splits` | `splits.json` | Made once by `scripts/make_splits.py` |
| `--gt` | `<data>/03_manual_refined/annotations` | Review tool decisions |
| `--out` | `<data>/benchmark_results` | CSV folder |

### What counts as what

- **Ground truth**: each picture's `furniture` decision in the review tool. `logo`, `header_footer`, `decorative` and `other` mean the picture should be removed (the positive class); `none` means it should be kept. Pictures without a decision are unreviewed and aren't scored.
- **Prediction**: a picture is removed if its `content_layer` is `"furniture"`. If it has a `classification` annotation, the first class is its predicted category.
- `00_source_pdfs` has no parsed output, so it isn't a stage. `01_raw_docling` marks every picture as body, so its recall is 0 and its precision is undefined (`—`).

### Metrics

- Overall: TP / FP / FN / TN, precision, recall, F1, false positive rate, accuracy.
- **False positive rate** (`fpr`): of all real figures, the share the stage removed by mistake = FP / (FP + TN).
- By category: **recall**, the share of that ground-truth category the stage removed. **Precision** is reported only when the stage predicts categories: of the pictures labelled with that category, the share that really are that category. **F1** too, and it's stricter than the recall next to it: a picture only counts as right if it was removed as that very category, so a header logo removed as `logo` lowers it.
- Per doc: the same overall metrics, in the CSV only.

### Output

The table is printed to the terminal, and the same numbers are written to:

- `figures_<split>_summary.csv`
- `figures_<split>_by_category.csv`
- `figures_<split>_by_doc.csv`

## Caption assignment

```bash
python -m src.benchmark captions --split dev
```

Same options and defaults as `figures` (`--split`, `--stage DIR` repeatable, `--data`, `--splits`, `--gt`, `--out`). To add your method's output:

```bash
python -m src.benchmark captions --split dev --stage 01_raw_docling --stage 02_post_processed --stage /path/to/my_method
```

### What counts as what

- **Scored pictures**: pictures whose `furniture` decision is `none` (real figures). Furniture pictures are not scored (their captions are dropped by design), and neither are unreviewed pictures.
- **Ground truth caption**: if the picture's caption was fixed in the review tool (`fixed`), its saved `captions` refs plus its typed caption (`caption_text`), if any. Otherwise, the picture's caption in `02_post_processed` (verdict `correct` → 02's caption, `intended` → no caption).
- **Prediction**: the picture's `captions` refs in the stage JSON, with their text read from that same JSON.
- **Matching is by text-block ID** (`self_ref`, e.g. `#/texts/441`), not by text. The prediction must start with the ground-truth refs, in the same order. Then:
  - no typed caption: the prediction has nothing more;
  - typed caption (text Docling has no block for): the rest of the prediction is new blocks (refs that aren't text blocks in 02) whose texts, joined with a space and normalized (NFKC, lowercase, whitespace collapsed), equal the typed text.

  The same text under a different ID doesn't match. `01_raw_docling` and `02_post_processed` can't add blocks, so for them a typed caption is always `wrong` or `missing`.
- **Method outputs must keep Docling's text IDs** and append any new text blocks at the end of `texts`. If a caption ref the stage links also exists in 02 with a different text, the run stops: the stage renumbered the blocks and comparing IDs would be meaningless.

| Ground truth caption | Prediction | Outcome |
|---|---|---|
| yes | same | `correct` |
| yes | different | `wrong` |
| yes | none | `missing` |
| none | some | `extra` |
| none | none | `correct_none` |

### Metrics

- Counts of the five outcomes, and **accuracy** = (`correct` + `correct_none`) / scored pictures.
- Per doc: the same, in the CSV only.

### Output

The table is printed to the terminal, and the same numbers are written to:

- `captions_<split>_summary.csv`: stage, n, the five outcomes, accuracy
- `captions_<split>_by_doc.csv`: the same per stage and doc
- `captions_<split>_by_picture.csv`: every scored picture: stage, doc, page, picture, `gt_refs`, `gt_text`, `pred_refs`, `pred_text`, outcome. Refs are space-separated; texts are joined with ` | `. A typed ground-truth caption shows as `typed` in `gt_refs` and as its text in `gt_text`.

## Table merging

```bash
python -m src.benchmark tables --split dev                  # every pair of a scored doc must be decided
python -m src.benchmark tables --split dev --decided-only   # skip undecided / on-hold pairs
```

Same options as `figures`; ground truth in `03_manual_refined/tables/<doc>.json` (made with `scripts/make_table_labels.py`, reviewed in the review tool's Data tables tab).

- **Candidate pair**: two body tables consecutive in reading order, A ending on page p and B starting on p + 1. Ground truth says `merge: true` (B continues A) or `false`.
- **Data tables only**: tables listed in `03_manual_refined/tables_not_data.json` (tables of contents, lists of figures / tables, glossaries and unit lists, page headers detected as tables) are skipped when pairs are formed, pairs touching them are dropped from the ground truth, and predicted merges touching them are ignored.
- **Prediction**: a merged table is one TableItem with one prov per piece. Each prov is matched to the 02 table on the same page with the highest bbox IoU (at least 0.5); consecutive provs are the predicted pairs. `01_raw_docling` and `02_post_processed` predict nothing.
- **Metrics**: TP / FP / FN / TN, precision, recall, F1 on merge pairs (TN = separate pairs left alone); **chains** (tables over 2+ pages, from the merge pairs) and **chain accuracy**, the share of chains one predicted table covers exactly.
- **False positive rate** (`fpr`): of all decided pairs that should stay separate, the share the stage merged by mistake = FP / (FP + TN).
- `--decided-only`: undecided pairs count neither way, and chains touching them are left out.
- Output: `tables_<split>_summary.csv`, `tables_<split>_by_doc.csv`, `tables_<split>_by_pair.csv` (gold pairs as tp / fn, plus fp).

Table merging v1 (`src/merging`, ; 13 features), `--stage 06_merge_v1`: dev (leave-one-company-out) P 0.980 / R 0.980 / F1 0.980, chain accuracy 0.929; test P 0.989 / R 0.999 / F1 0.994, chain accuracy 0.991.

## Dev / test split

A local `splits.json` (`scripts/make_splits.py`) puts 35 docs in dev and 15 in test, grouped by company ID so a company's docs are all on one side. Tune on `dev`. Run `test` only on a finished method.

## Combined run

One command scores all three methods on every pipeline stage. It prints one table per method, then the CSV paths:

```bash
python -m src.benchmark.combined --split dev    # or --split test (run only on finished methods)
```

| Method | Stages |
|---|---|
| figures | `01_raw_docling`, `02_post_processed`, `04_filter_v1` (dev, out-of-fold) / `04_filter_v1_test` (test), `07_pipeline` |
| captions | `01_raw_docling`, `02_post_processed`, `05_caption_v1`, `05_caption_v2`, `07_pipeline` |
| tables | `02_post_processed`, `06_merge_v1`, `07_pipeline` |

`07_pipeline` is the output of all three methods in a row (`src/pipeline`), so every method can be compared with the same method on its own.

The stages are listed in `STAGES` at the top of `combined.py`; a new stage only has to be added there. If a stage folder is missing, the run stops before scoring anything and names the folder.

It calls `figures.run`, `captions.run` and `tables.run` unchanged, so the numbers equal the separate runs. Table pairs without a decision are skipped (same as `--decided-only`). Output goes to `results/combined/`: the three benchmarks' own CSVs plus `combined_<split>_summary.csv` (one row per method and stage; a cell is empty when the number doesn't exist for that method). `n` is the number of reviewed pictures for figures, real figures for captions and decided pairs for tables. `--split all` is refused, because filtering v1 writes dev and test to different folders. Options: `--data`, `--splits`, `--gt` (annotations folder, for figures and captions only), `--out`.

### Final results (2026-12-16, captions scored again on 2026-12-21)

Test was run once per finished method, with everything chosen on dev (two exceptions, both second looks: the logo cutoff and the 13-feature table model). Captions were scored again after [their labels were checked](../../docs/caption_correction.md#the-labels-were-checked-again). Dev numbers are
leave-one-company-out and a little optimistic, because features and cutoffs were chosen on dev. `07_pipeline` is the final output: all three methods in a row.

**Figure filtering** (false positive rate = real figures wrongly removed)

| Split | Stage | Pictures | Precision | Recall | F1 | False positive rate | Accuracy |
|---|---|---|---|---|---|---|---|
| dev | `01_raw_docling` | 6,573 | — | 0.000 | 0.000 | 0.000 | 0.321 |
| dev | `04_filter_v1` | 6,573 | 1.000 | 0.998 | 0.999 | 0.000 | 0.999 |
| dev | `07_pipeline` | 6,573 | 1.000 | 0.998 | 0.999 | 0.000 | 0.999 |
| test | `01_raw_docling` | 5,827 | — | 0.000 | 0.000 | 0.000 | 0.181 |
| test | `04_filter_v1_test` | 5,827 | 0.999 | 0.997 | 0.998 | 0.006 | 0.997 |
| test | `07_pipeline` | 5,827 | 0.999 | 0.997 | 0.998 | 0.006 | 0.997 |

**Caption correction** (real figures only; accuracy = right caption, or rightly none)

| Split | Stage | Figures | Correct | Wrong | Missing | Extra | Rightly none | Accuracy |
|---|---|---|---|---|---|---|---|---|
| dev | `01_raw_docling` | 2,107 | 1,763 | 61 | 246 | 17 | 20 | 0.846 |
| dev | `05_caption_v1` | 2,107 | 2,000 | 35 | 35 | 0 | 37 | 0.967 |
| dev | `05_caption_v2` | 2,107 | 2,009 | 50 | 11 | 0 | 37 | 0.971 |
| dev | `07_pipeline` | 2,107 | 2,009 | 50 | 11 | 0 | 37 | 0.971 |
| test | `01_raw_docling` | 1,057 | 827 | 20 | 178 | 0 | 32 | 0.813 |
| test | `05_caption_v1` | 1,057 | 941 | 18 | 66 | 0 | 32 | 0.921 |
| test | `05_caption_v2` | 1,057 | 951 | 27 | 47 | 3 | 29 | 0.927 |
| test | `07_pipeline` | 1,057 | 951 | 27 | 47 | 2 | 30 | 0.928 |

**Table merging** (table pairs on consecutive pages; false positive rate = separate tables wrongly merged; chain accuracy = multi-page tables put together exactly)

| Split | Stage | Pairs | Precision | Recall | F1 | False positive rate | Chain accuracy |
|---|---|---|---|---|---|---|---|
| dev | `06_merge_v1` | 1,086 | 0.980 | 0.980 | 0.980 | 0.024 | 0.929 |
| dev | `07_pipeline` | 1,086 | 0.980 | 0.980 | 0.980 | 0.024 | 0.929 |
| test | `06_merge_v1` | 1,116 | 0.989 | 0.999 | 0.994 | 0.021 | 0.991 |
| test | `07_pipeline` | 1,116 | 0.989 | 0.999 | 0.994 | 0.021 | 0.991 |

## Tests

```bash
python -m pytest tests
```
