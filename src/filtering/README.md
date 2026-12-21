# Figure filtering v1

Decides, for every picture in a raw Docling document, whether it is furniture (`header_footer`, `logo`, `other`, `decorative`) to remove from the body, or a real figure to keep. One logistic regression per category; features come from `01_raw_docling` only.

From the repo root, in the conda env (`conda activate docling-cleanup`). Common options: `--data DIR` (default `benchmark_data`), `--splits FILE` (default `splits.json`).

Paths: `--input` (figures) and `--stage` (errors and cutoffs, unless absolute) are folder names under `--data`. Every `--out`, and `--model`, is a plain path relative to the current directory, not to `--data`: `figures --out 04_filter_v1_test` writes to `./04_filter_v1_test` in the repo root. Write `--out benchmark_data/04_filter_v1_test` (from the repo root), or leave `--out` out to get the default under `--data`.

## Commands

```bash
python -m src.filtering features --split dev                      # feature dump -> <data>/features/dev_features.csv
python -m src.filtering analyze --category all                    # per-category feature report -> <data>/features/analysis/
python -m src.filtering train --split dev                         # fit the models -> models/filter_v1.json
python -m src.filtering figures --split dev --cv company          # out-of-fold dev predictions -> <data>/04_filter_v1/
python -m src.filtering figures --split test --out benchmark_data/04_filter_v1_test   # final model on test, in the folder the combined benchmark reads
python -m src.filtering errors --stage 04_filter_v1 --split dev --out errors_dev.csv
python -m src.filtering tune --split dev                          # threshold sweep -> <data>/features/tuning/
python -m src.filtering ablate --split dev                        # feature ablation -> <data>/features/ablation/
python -m src.filtering cutoffs --stage 04_filter_v1 --split dev --out cutoffs_dev.csv   # cutoff vs false positive rate
python -m src.benchmark figures --split dev --stage 01_raw_docling --stage 02_post_processed --stage 04_filter_v1
```

| Subcommand | What it does |
|---|---|
| `features` | One row per picture: the id columns, the ground-truth label (from `03_manual_refined`, for analysis only) and every feature in `CATEGORY_FEATURES`, including the 0/1 pair columns `pair_<id>_<name>`. |
| `analyze` | For one category's features: spread per label and the best single cutoff (balanced accuracy, caught, false catches). |
| `train` | Computes features from `01_raw_docling` (no labels), fits one model per category on the reviewed pictures of the split (dev only), writes the model JSON. |
| `figures` | Applies the models to `--input` (default `01_raw_docling`) and writes one DoclingDocument JSON per doc to `--out` (default `<data>/04_filter_v1`), plus `filter_v1_predictions.csv` (every picture's probabilities and rule; rows of docs not in this run are kept, so dev and test runs into the same folder don't overwrite each other). `--model PATH` picks the model file (not allowed with `--cv`). `--split dev` requires `--cv company`; test uses the final model and refuses `--cv`; `--split all` is refused (run dev and test separately). `--cv company` scores each doc with models trained without its group (leave-one-group-out), so dev scores aren't scores on training data. A group is a company (doc-name prefix before the first `_`); companies that share a document with identical text (hash of all text items) are one group, since the same report can be filed under two company ids (on dev: 30 groups for 31 companies). Prints the counts per category, `pass_on` and `keep`. |
| `errors` | Every FP (kept picture removed), FN (furniture kept) and wrong category (furniture removed as another category) in a stage folder: doc, page, ref, ground truth, removed, predicted category, rule (`filter_v1:<category>`, `pass_on`, `keep`), and the probabilities if the stage has `filter_v1_predictions.csv`. |
| `cutoffs` | How the cutoff changes recall, precision and the false positive rate (real figures wrongly removed / all real figures), for remove vs keep only. Reads the probabilities a stage saved in `filter_v1_predictions.csv` and the labels; it trains nothing, so it works for dev and test. One row for v1's own cutoffs, then one row per cutoff from 0.05 to 0.95 used as `min_conf` for all four kinds, with the margin rule as it is. It's for looking, not for choosing: cutoffs are chosen on dev, with `tune`. |

## Tuning and ablation (dev only)

Both recompute the leave-one-group-out probabilities exactly as `figures --split dev --cv company` does (same folds and fits, unrounded) and score them in memory with the benchmark's definitions (`Counts`, `CategoryCounts` from `src.benchmark.figures`); `pass_on` counts as kept. Both accept only `--split dev`.

- `tune` sweeps the decision thresholds: each category's `min_conf` in {0.3 … 0.9} x `margin` in {0, 0.05, 0.1, 0.2, 0.3, 0.5} with the other categories at the defaults, and the shared `keep_below` in {0.3, 0.4, 0.5, 0.6} (it only moves pictures between keep and `pass_on`). Every setting gets overall TP/FP/FN/P/R/F1, per category the category-correct recall (removed as that category), precision and F1, their mean, and the `pass_on` count. `tuning_dev.csv` has every setting; `tuning_dev.md` lists the top settings for two objectives, overall removal F1 and mean per-category F1, plus each category's best combined (picked and scored on the same dev data, so optimistic). It doesn't change the thresholds.
- `ablate` reruns the cross-validation with features dropped, at the current `THRESHOLDS`: full; no pair features at all; per category, no pairs and each single feature dropped. `ablation_dev.csv` / `.md`: overall P/R/F1 and its change from full, per-category R / P as in the benchmark, mean category F1, `pass_on`.

## Model

- Features per category: `MODEL_FEATURES` in `model.py`. Pair L2 is in the dump but not in the logo model (it added false catches). Pair thresholds: the named constants at the top of `features.py`.
- Per category: `StandardScaler`, then scikit-learn `LogisticRegression` (L2, `C=1.0`, `class_weight="balanced"`, `max_iter=1000`), category vs every other label (`none` included).
- Saved as JSON, no pickle: scaler mean/scale, coefficients, intercept and feature names per category, the logo keyword list, the thresholds and the training docs. Prediction uses numpy only.

Dev cross-validation numbers are optimistic: the pair cutoffs, feature lists and thresholds were chosen on all of dev (see Decision rule).

## Decision rule

`p_c` is each category model's probability; `top` the highest, `second` the next highest.

1. **Remove** as `top` if `p_top >= min_conf[top]` and either `p_top - p_second >= margin[top]` or `p_second >= min_conf[second]` (both top categories are confident it's furniture). So a category's `min_conf` also counts when it's the runner-up.
2. Else **keep** if `p_top < keep_below` (a confident `none`).
3. Else **pass_on**: kept in body for now (the benchmark counts it as kept), marked so it can be found later.

All thresholds are set in one place, `THRESHOLDS` in `model.py`, and copied into the model JSON. v1's values:

| Category | `min_conf` | `margin` |
|---|---|---|
| header_footer | 0.3 | 0.1 |
| logo | 0.8 (0.5 until 2026-12-16) | 0.1 |
| other | 0.5 | 0.2 |
| decorative | 0.3 | 0.2 |

`keep_below = 0.5`.

**How they were chosen:** starting from 0.5 / 0.2 / 0.5 everywhere, `tune` swept each category's (`min_conf`, `margin`) on the dev leave-one-group-out probabilities with the others fixed. v1 takes each category's best setting for overall removal F1 (objective a), combined; ties went to the setting closest to the starting values. The alternative objective, mean per-category F1, was not used.

**Changed on 2026-12-16:** the logo `min_conf`, from 0.5 to 0.8 (same features, same weights). Losing a real figure is worse than keeping a logo, and 8 of the 9 real figures v1 removed on dev were called `logo`. v1 now keeps a few more pieces of furniture, mostly small company logos in page headers and footers, to lose fewer real figures:

| Split | Logo `min_conf` | Real figures removed (FP) | Furniture kept (FN) | False positive rate | Recall | F1 |
|---|---|---|---|---|---|---|
| dev (out-of-fold) | 0.5 | 9 | 1 | 0.43 % | 99.98 % | 0.9989 |
| dev (out-of-fold) | **0.8** | 1 | 7 | 0.05 % | 99.84 % | 0.9991 |
| test | 0.5 | 16 | 2 | 1.51 % | 99.96 % | 0.9981 |
| test | **0.8** | 6 | 13 | 0.57 % | 99.73 % | 0.9980 |

**Caveat:** the thresholds, the pair cutoffs and the feature lists were all chosen on dev, so dev cross-validation numbers are optimistic; the test split is the more honest number. It has been scored twice, though: first with the original cutoffs, then after the logo change, which was chosen on dev but when the test errors of the old cutoff were already known.

## Output format

A copy of the input JSON, written with the same formatting (`indent=2`). Only these pictures change:

- **Removed:** `content_layer: "furniture"`, `captions: []` (the caption text items stay where they are), and `annotations` gets
  `{"kind": "classification", "provenance": "filter_v1:<category>", "predicted_classes": [{"class_name": "<category>", "confidence": p}]}`.
- **pass_on:** stays in body with its captions; `annotations` gets the same shape with `provenance: "filter_v1:pass_on"` and `class_name: "pass_on"` (confidence = `p_top`).

Every other picture, text and field is unchanged, with the same refs in the same order. If nothing is removed or passed on, the output file is byte-identical to the input.

**In Markdown** (checked with docling-core 2.80 and 2.110 on dev): docling-core prints no text that sits inside a removed picture, so the caption texts of removed pictures (40 on dev) are missing from the Markdown of this output. It also prints the `pass_on` note, as the words "Pass on". The pipeline (`src/pipeline`) has neither problem: it moves those texts out of the picture, and it reports unsure pictures instead of writing a note.
