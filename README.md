# Docling cleanup pipeline

[![tests](https://github.com/freddyp3/Docling-Cleanup-Pipeline-RAG/actions/workflows/test.yml/badge.svg)](https://github.com/freddyp3/Docling-Cleanup-Pipeline-RAG/actions/workflows/test.yml)

Repairs what [Docling](https://github.com/docling-project/docling) gets wrong in long PDF reports, so they work better as input for RAG: logos kept as figures, missing captions, and tables cut at every page break.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/architecture-dark.png">
  <img alt="Docling reports go through a Redis job queue to parallel Celery workers, which filter figures, link captions and merge tables with logistic regression, ask a local VLM and then a frontier model if unsure, and store the result in PostgreSQL" src="docs/images/architecture.png">
</picture>

- **Small models first.** Logistic regressions need about a second per report on a CPU. Only unsure cases, about 5 per report, go to a local VLM and then to Claude.
- **Measured** on 15 reports from companies the models never saw.
- **Survives crashes.** Tests kill workers at every step, wipe Redis and stop PostgreSQL: no document is lost or stored twice.

## Quick start

```bash
pip install -r requirements.txt        # Python 3.12, or: conda env create -f environment.yml
python -m src.pipeline --file report.json --out report_clean.json
```

`report.json` is Docling's output, made with `generate_picture_images=True` and `save_as_json`. No GPU, API key or database needed: the trained models are in `models/`.

## Results

On the 15 test reports.

| | This pipeline |
|---|---|
| Real figures removed by mistake (of 1,057) | **6 (0.6 %)** |
| Logos, headers and other furniture left in (of 4,770) | 13 |
| Figures with the right caption (of 1,057) | **981 (92.8 %)** |
| Cut tables put back together exactly (of 213) | **211** |
| Separate tables joined by mistake (of 377 pairs) | 8 (2.1 %) |

Raw Docling gets 81.3 % of the captions right. Most tables are easy cases. Scores are for the logistic regressions alone. Details: the write-ups below.

The cascade (local VLM, then Claude) brings the mistakes of all three steps on these reports from 104 to 81. Claude was simulated for that: [how the cascade was improved, and what didn't work](docs/cascade_improvements.md).

## How it works

| Step | What it does | Write-up |
|---|---|---|
| 1. [Figure filter](src/filtering/README.md) | Marks pictures that aren't figures: page headers and footers, logos, signatures, decoration | [docs/figure_filtering.md](docs/figure_filtering.md) |
| 2. [Caption linker](src/captioning/README.md) | Links every figure to its own caption | [docs/caption_correction.md](docs/caption_correction.md) |
| 3. [Table merger](src/merging/README.md) | Joins tables that continue on the next page | [docs/table_merging.md](docs/table_merging.md) |

Optional, set up in `.env` (copy [.env.example](.env.example)):

- **[Cascade](src/cascade/README.md)**: `--cascade` asks a local VLM when any of the three steps is unsure, then Claude if you switch it on. With `--pdf report.pdf`, Claude also reads captions that Docling missed.
- **[Workers](src/workers/README.md)**: many documents at once, with Celery, Redis and PostgreSQL.

```bash
python -m src.storage init
python -m src.workers start --concurrency 4 --beat
python -m src.workers enqueue FOLDER
```

## Tests

```bash
python -m pytest
```

1,096 tests, on [made-up reports](tests/synthetic.py) and with fake vision models, so no data or API key is needed. Storage and worker tests start their own PostgreSQL and Redis, and are skipped if those aren't installed.

## Repository

| Path | |
|---|---|
| `src/pipeline` | the three steps in a row, and the command |
| `src/filtering`, `src/captioning`, `src/merging` | one package per step: features, model, training, evaluation |
| `src/cascade`, `src/workers`, `src/storage` | vision models, Celery tasks, SQL |
| `src/benchmark` | [how the scores are defined](src/benchmark/README.md), and the commands that compute them |
| `src/review_tool` | [local web app](src/review_tool/README.md) for labelling: the PDF next to the parsed output |
| `models/`, `results/` | trained models as JSON, and total scores |

The reports and their labels are private, so they aren't here. To train and score on your own documents, put them in `benchmark_data/` in the layout that [the benchmark docs](src/benchmark/README.md) describe.

## Limits

English documents only. Captions of tables, and tables that continue in the next column of a page, aren't handled. Whether RAG answers improve hasn't been measured, nor the cascade with the real Claude API.
