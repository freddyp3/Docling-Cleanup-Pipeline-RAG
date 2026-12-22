# Total scores

One file per benchmark and split, written by `python -m src.benchmark.combined`. How each score is defined, and the same numbers as tables: [src/benchmark/README.md](../src/benchmark/README.md).

- `combined_<split>_summary.csv`: every method and stage
- `figures_*`, `captions_*`, `tables_*`: the counts behind them
- `figures_<split>_by_category.csv`: per kind of furniture
- `cascade_dev_summary.csv`: with and without the vision models, dev only, with a simulated Claude ([how](../docs/cascade_improvements.md))

**dev** is the 35 reports the methods were built on, scored by models that never saw the report's company. **test** is 15 reports from other companies. Scores per report aren't published, because the reports aren't either.
