# Pipeline

One command that takes raw Docling output and writes the cleaned document: **figure filtering, then caption correction, then table merging**. Figures go first so that logos can't take captions.

## Run

From the repo root, in the conda env `docling-cleanup`:

```bash
python -m src.pipeline --file report.json --out report_clean.json   # any raw Docling JSON
python -m src.pipeline --file report.json --pdf report.pdf          # with captions from the PDF that Docling didn't read well
python -m src.pipeline --split dev                                  # the benchmark documents -> <data>/07_pipeline/
python -m src.benchmark.combined --split dev                        # score the result on all three methods
```

`--file` needs only this repo and the input file: no data folder, no internet. The PDF is optional: with `--pdf`, captions that Docling lost, cut off or glued together come from the PDF's own text. That needs `pdftotext` from poppler. `--split` finds the PDFs in `00_source_pdfs/` by itself, and the [workers](../workers/README.md) use the one next to the JSON. Without `--out` it writes `report_clean.json` next to the input. A report takes about 0.7 s (dev: at most 3.3 s), with the PDF about 1 s more.

From code: `cleaned, summary = clean(doc, Models.load(), pdf=path)`, both from `src.pipeline.steps`. `doc` is the JSON as a dict.

## What it prints

```
report.json: 134 pages, 0.7 s
  Pictures: 106 of 217 removed: 104 page headers / footers, 2 logos, 0 signatures / seals, 0 decorative
            not sure, so kept: 8 (page 106, 118, 119, 120, 121, 122)
  Captions: 12 changed
            given, but not sure: 7 (page 39, 41, 54, 68, 106, 115)
  Tables:   35 before, 33 after: 4 pieces joined into 2
            not sure, so left apart: 0
            joined, but the pieces have different column counts: 0
-> report_clean.json
```

| Line | Meaning |
|---|---|
| Pictures | Removed pictures stay in the file, marked as page furniture. They aren't in the Markdown. |
| not sure, so kept | Looks like furniture, but the model isn't confident. |
| Captions | Pictures that now have another caption than Docling gave them, or have one for the first time, or no longer have one. |
| from the PDF | Only with `--pdf`: captions that were added, because Docling didn't read them well. |
| given, but not sure | The best caption found, with a probability under 50 %. |
| Tables | A table that runs over several pages is now one table. A repeated header is dropped. |
| not sure, so left apart | Two tables that may belong together (page where the first one ends). |
| different column counts | Joined, but Docling read a different number of columns on some page, so values can sit under the wrong header. |

The page numbers are where a person should look. With `--cascade`, [stronger models](../cascade/README.md) look first, in all three steps, and only what they don't solve is listed. These remarks are only printed (and in `summary`). They aren't written into the document, because docling-core would print them as text in the Markdown.

## What was measured (dev, 35 reports, models that never saw the report's company)

Each method scores the same in the pipeline as on its own: 1 of 2,107 real figures removed by mistake, caption accuracy 0.981, table merging F1 0.980.

1. **Table merging gets another input than it was trained on**: our own filtered and corrected document instead of `02_post_processed`. No decision changed. For 12 of the 1,086 scored pairs the probability moved, by less than 0.1.
2. **Tables of contents are recognised by Docling's own label** (`document_index`), because a new document has no reviewed list of them. The score stays the same. The reviewed list also leaves out lists of abbreviations, and the label doesn't, so the pipeline joins 60 more pairs, all inside such lists. By eye, 58 of them continue the same list and 2 join two lists that follow each other.

Nothing gets lost: all 35 documents load in docling-core and export to Markdown, every text that was in the Markdown is still there, and the only missing table rows are 534 repeated headers. The caption text of a removed picture is moved out of that picture, because docling-core prints nothing that is inside one. Running the pipeline on its own output changes nothing more.

## What it can't do

- It looks at the pictures themselves, and Docling only saves those in the JSON when asked to (`generate_picture_images=True`). Without them it still works and says so, but leaves more furniture in (73 pieces on dev instead of 7).
- If Docling didn't mark a repeated header as a header, that row stays in the middle of the joined table (12 of 650 joined pieces on dev).
- It can't fix what Docling didn't read, except for "Figure N" captions with `--pdf`. The limits of each method are in `src/filtering`, `src/captioning` and `src/merging`.

## Code

`steps.py`: the three steps on one document. `__main__.py`: the command and the printed report. `folds.py`: only for `--split dev`, trains the models that never saw a report's company. It's the only part that reads the labels. Tests: `tests/test_pipeline.py`.

The trained models are `models/filter_v1.json`, `caption_v2.json` and `merge_v1.json`. To make them again: `python -m src.filtering train`, `python -m src.captioning run --split dev`, `python -m src.merging train`.
