# Cascade

Every step of the pipeline is a logistic regression. When one isn't sure, the cascade asks Claude. To cut costs, a small local vision model (VLM) can go first. How it got here, with the scores: [docs/cascade_improvements.md](../../docs/cascade_improvements.md).

```
logistic regression  -- sure --------------------------------> done
   | not sure
   v
small local VLM (Ollama)  -- confidence >= VLM_MIN_CONF -----> done      optional; captions, tables: only if it agrees with the logistic regression
   | not sure, no answer, or it disagrees
   v
frontier model (Anthropic API)  -- >= FRONTIER_MIN_CONF -----> done
   | not sure, no answer, or switched off
   v
the result without a cascade
```

| Step | The question | Asked when the probability is | What the model gets | Nobody is sure |
|---|---|---|---|---|
| Figure filtering | Which kind of picture is this? | in between (`pass_on`) | the picture, its place, its caption | the picture stays |
| Caption correction | Which of these text blocks is the caption, if any? | 0.1 to 0.8 | the picture (Claude: the whole page, if there is an image of it), the places of the other figures, up to 12 blocks: the likely ones, text close by, and figure captions of the pages before and after | as without a cascade |
| Table merging | Does this table continue the one before it? | 0.2 to 0.9 | text only: titles, headers, the rows at the page break, the text in between | as without a cascade |

## Run

Copy `.env.example` to `.env` and fill in what you use (all options: `src/config.py`). For Claude, set `FRONTIER_ENABLED=true` and `ANTHROPIC_API_KEY`. For the local VLM, set `VLM_ENABLED=true` and run `ollama pull qwen2.5vl:3b`.

```bash
python -m src.pipeline --file report.json --out report_clean.json --cascade
python -m src.benchmark cascade --split dev      # figures: agreement with the reviewers, and pictures per tier -> results/cascade/

python -m src.pipeline --split dev --cascade --out benchmark_data/07_pipeline
python -m src.benchmark.combined --split dev     # all three steps: compare with the scores without --cascade
```

Without `--cascade` the pipeline does exactly what it did before, and reads no `.env`.

## Captions that Docling didn't read

Claude may also read a caption from the page, if none of the blocks holds it. It needs an image of the page: either Docling saved it (`generate_page_images=True`), or you give the PDF, which needs `pdftoppm` from poppler. With the PDF, captions that it holds as text are already found [without Claude](../captioning/README.md), and are among the blocks:

```bash
python -m src.pipeline --file report.json --pdf report.pdf --cascade
```

`--split` finds the PDFs in `00_source_pdfs/` by itself. The workers only use images from the JSON.

- Only Claude does this, never the local model.
- It reads twice, the second time from a close-up and without the first answer. Both have to be the same, with a confidence of at least 0.8. Otherwise nothing changes.
- The new text block has an empty `orig` and the place of its picture. The pipeline prints the pages: please check them.

## Rules

- **No model failure changes the result or stops a document.** A timeout, a broken answer or an unknown label counts as "no answer", and the next tier is asked.
- **The local VLM only confirms** captions and tables: it is often sure and wrong, so if it says something else than the logistic regression, Claude decides. Without Claude, nothing changes then. Pictures it decides alone if it's sure.
- **Both models are off by default.** Claude, because it costs money and leaves the machine; the local VLM, because it is slightly less accurate than asking Claude directly. With both off, `--cascade` stops with a message.
- **Claude sees parts of the reports.** The cascade sends pictures, captions, table rows and, for captions, whole pages to Anthropic.
- A model that can't be reached is skipped for the rest of the document, in all steps, after 3 failures in a row, one with a wrong key or name after the first.
- The workers and the benchmark save every answer at once, so a question isn't paid for twice. After a crash, only the question that was open at that moment is asked again. Failures aren't saved.
- Figure and caption questions need the image in the JSON, table questions need cells. Without them nothing is asked.

## How it's tested

With made-up documents and fake models that answer right, wrong, late, broken or not at all. With a simulated Claude, it brings the mistakes from 93 to 59 on the 35 dev reports, and from 104 to 79 on the 15 test reports. With the real local VLM in front: 67 and 81. The real API hasn't been scored.

## Code

`cascade.py`: the order of the tiers. `vlm.py`, `frontier.py`: one tier each. `pages.py`: images of whole pages. `question.py`: the questions and the check of the answer, the same for both tiers. `types.py`: shared types. Tests: `tests/test_cascade*.py`, `tests/test_benchmark_cascade.py`.
