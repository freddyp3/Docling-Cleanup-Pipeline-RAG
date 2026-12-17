"""Dev only: models for an honest score. Each document gets models trained without its company (leave one company out).

This is the only part of the pipeline that reads the labels in 03_manual_refined, and only to train.
"""

from __future__ import annotations

from pathlib import Path

from src.benchmark.figures import load_ground_truth
from src.captioning import model as captioning
from src.filtering import model as filtering
from src.filtering.features import load_keywords
from src.merging import model as merging

from .steps import Models


def company_models(data_dir: Path, docs: list[str]) -> dict[str, Models]:
    """{document: its models}. The groups are the same for all three steps; companies that filed the same report are one group."""
    quiet = lambda *_: None
    keywords = load_keywords(data_dir)
    truth = load_ground_truth(data_dir / "03_manual_refined" / "annotations", docs)
    pictures = filtering.load_features(data_dir, docs, keywords, log=quiet)
    captions, _, hashes = captioning.load_rows(data_dir, docs)
    tables, _ = merging.load_rows(data_dir, docs, log=quiet)
    models = {}
    for train, held_out in filtering.cv_folds(docs, hashes):
        fold = Models(
            filtering.fit({d: pictures[d] for d in train}, truth, keywords),
            captioning.fit([r for d in train for r in captions[d]], training_docs=train),
            merging.fit([r for d in train for r in tables[d]], train),
        )
        models.update(dict.fromkeys(held_out, fold))
    return models
