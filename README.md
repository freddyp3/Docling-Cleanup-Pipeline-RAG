# Docling cleanup pipeline

[![tests](https://github.com/freddyp3/Docling-Cleanup-Pipeline-RAG/actions/workflows/test.yml/badge.svg)](https://github.com/freddyp3/Docling-Cleanup-Pipeline-RAG/actions/workflows/test.yml)

[Docling](https://github.com/docling-project/docling) converts PDF reports to JSON. On long technical reports it makes three kinds of mistakes that matter for RAG: page logos are kept as figures, figures have a wrong caption or none, and a table that runs over several pages comes out as several tables. This pipeline takes Docling's JSON and corrects all three.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/architecture-dark.png">
  <img alt="Docling reports go through a Redis job queue to parallel Celery workers, which filter figures, link captions and merge tables with logistic regression, optionally ask a local VLM and then a frontier model if unsure, and store the result in PostgreSQL. A before and after picture shows a logo removed, a caption added and a split table joined" src="docs/images/architecture.png">
</picture>

Each step is a logistic regression on layout and text features, trained on 35 labelled reports. It runs on a CPU, at about 90 pages per second. Cases that a step is unsure about, around 5 per report, can go to Claude. To cut API costs, a local vision model (Qwen2.5-VL 3B) can look at them first, so that fewer reach Claude.

## Usage

Python 3.12.

```bash
pip install -r requirements.txt
python -m src.pipeline --file report.json --pdf report.pdf --out report_clean.json
```

`report.json` is a Docling document saved with `save_as_json`, converted with `generate_picture_images=True`. `--pdf` is optional and needs [poppler](https://poppler.freedesktop.org): captions that Docling lost or cut off then come from the PDF's own text. The trained models are in `models/`.

I use Claude as the frontier model. To have Claude check the unsure cases, copy [.env.example](.env.example) to `.env`, set `FRONTIER_ENABLED=true` and your API key, and add `--cascade`. `VLM_ENABLED=true` puts the local model in front. With `--pdf`, Claude can also read captions that are only in an image. Setup: [src/cascade](src/cascade/README.md).

To process many documents in parallel, with Celery, Redis and PostgreSQL:

```bash
python -m src.storage init
python -m src.workers start --concurrency 4 --beat
python -m src.workers enqueue FOLDER
```

`FOLDER` holds the Docling JSONs, each with its PDF next to it under the same name (optional, as above). If a worker dies, its document goes back in the queue and continues from its last checkpoint. Details: [src/workers](src/workers/README.md).

## Results

Measured on 15 reports (4,207 pages) from companies that aren't in the training data ([setup](docs/cascade_improvements.md))

| | |
|---|---|
| **Figure filtering** (5,827 pictures) | |
| Precision / recall | 99.9 % / 99.9 % |
| F1 | 0.999 |
| False positive rate (real figures removed) | 0.6 % |
| **Caption correction** (1,057 figures) | |
| Accuracy, without Claude | 95.1 % |
| **Table merging** (1,116 table pairs) | |
| Precision / recall | 99.7 % / 99.9 % |
| F1 | 0.998 |
| False positive rate (separate tables joined) | 0.5 % |
| Split tables put back together exactly | 211 of 213 |
| **Speed** | 4,207 pages in 46 s on a laptop CPU, with reading the PDFs |

How each step works, what else was tried, and what it still gets wrong:

- [Figure filtering](docs/figure_filtering.md)
- [Caption correction](docs/caption_correction.md)
- [Table merging](docs/table_merging.md)
- [Cascade](docs/cascade_improvements.md)

## Limitations

- English only.
- Captions of tables aren't corrected.
- Tables that continue in the next column of the same page aren't merged.

## Development

```bash
python -m pytest
```

The code is in `src/`, with one package per step (`filtering`, `captioning`, `merging`) and a README in each. The reports and labels are private. To train and evaluate on your own, see [src/benchmark](src/benchmark/README.md).
