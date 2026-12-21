# Cascade

Every step of the pipeline is a logistic regression. When one isn't sure (`pass_on`), the cascade asks a small local vision model, and then a frontier model.

```
logistic regression  -- sure --------------------------------> done
   | not sure (pass_on)
   v
small local VLM (Ollama)  -- confidence >= VLM_MIN_CONF -----> done
   | not sure, or no answer
   v
frontier model (Anthropic API)  -- >= FRONTIER_MIN_CONF -----> done
   | not sure, no answer, or switched off
   v
the result without a cascade
```

| Step | The question | What the model gets | Nobody is sure |
|---|---|---|---|
| Figure filtering | Which kind of picture is this? | the picture, its place, its caption | the picture stays |
| Caption correction | Which of these text blocks is the caption, if any? | the picture, up to 5 blocks and their places | the most likely block stays the caption |
| Table merging | Does this table continue the one before it? | text only: titles, headers, the rows at the page break, the text in between | the tables stay apart |

## Run

Copy `.env.example` to `.env` and fill in what you use (all options: `src/config.py`). For the local model: `ollama pull qwen2.5vl:3b`.

```bash
python -m src.pipeline --file report.json --out report_clean.json --cascade
python -m src.benchmark cascade --split dev      # figures: agreement with the reviewers, and pictures per tier -> results/cascade/

python -m src.pipeline --split dev --cascade --out benchmark_data/07_pipeline
python -m src.benchmark.combined --split dev     # all three steps: compare with the scores without --cascade
```

Without `--cascade` the pipeline does exactly what it did before, and reads no `.env`.

## Rules

- **No model failure changes the result or stops a document.** A timeout, a broken answer or an unknown label counts as "no answer", and the next tier is asked.
- **The frontier model is off by default** (`FRONTIER_ENABLED`). It sends pictures, captions and table rows from the reports to Anthropic.
- A model that can't be reached is skipped for the rest of the document, in all steps, after 3 failures in a row, one with a wrong key or name after the first.
- The workers and the benchmark save every answer at once, so a question isn't paid for twice. After a crash, only the question that was open at that moment is asked again. Failures aren't saved.
- Figure and caption questions need the image in the JSON, table questions need cells. Without them nothing is asked.

## How it's tested

With made-up documents and fake models that answer right, wrong, late, broken or not at all. Agreement with human reviewers on real reports hasn't been measured yet: the benchmark command above does that, given labelled data and a running model.

## Code

`cascade.py`: the order of the tiers. `vlm.py`, `frontier.py`: one tier each. `question.py`: the three questions and the check of the answer, the same for both tiers. `types.py`: shared types. Tests: `tests/test_cascade*.py`, `tests/test_benchmark_cascade.py`.
