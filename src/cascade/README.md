# Cascade

For the pictures that the logistic regression of figure filtering isn't sure about: ask a small local vision model, then a frontier model.

```
logistic regression  -- sure --------------------------------> remove or keep
   | not sure (rule pass_on)
   v
small local VLM (Ollama)  -- confidence >= VLM_MIN_CONF -----> remove or keep
   | not sure, or no answer
   v
frontier model (Anthropic API)  -- >= FRONTIER_MIN_CONF -----> remove or keep
   | not sure, no answer, or switched off
   v
the picture stays
```

## Run

Copy `.env.example` to `.env` and fill in what you use (all options: `src/config.py`). For the local model: `ollama pull qwen2.5vl:3b`.

```bash
python -m src.pipeline --file report.json --out report_clean.json --cascade
python -m src.benchmark cascade --split dev      # agreement with the reviewers, and pictures per tier -> results/cascade/
```

Without `--cascade` the pipeline does exactly what it did before, and reads no `.env`.

## Rules

- **No model failure removes a picture or stops a document.** A timeout, a broken answer or an unknown label counts as "no answer", and the next tier is asked.
- **The frontier model is off by default** (`FRONTIER_ENABLED`). It sends pictures and captions from the reports to Anthropic.
- A model that can't be reached is skipped for the rest of the document after 3 failures in a row, one with a wrong key or name after the first.
- The workers and the benchmark save every answer at once, so a picture isn't paid for twice. After a crash, only the question that was open at that moment is asked again. Failures aren't saved.
- A picture without an image in the JSON isn't asked.

## How it's tested

With made-up documents and fake models that answer right, wrong, late, broken or not at all. Agreement with human reviewers on real reports hasn't been measured yet: the benchmark command above does that, given labelled data and a running model.

## Code

`cascade.py`: the order of the tiers. `vlm.py`, `frontier.py`: one tier each. `question.py`: the prompt and the check of the answer, the same for both. `types.py`: shared types. Tests: `tests/test_cascade*.py`, `tests/test_benchmark_cascade.py`.
