"""Create a fixed dev/test split of the evaluation documents.

Docs are grouped by company ID (the leading number in the filename), so every
doc from one company lands on the same side. Run once and keep the output: a new split makes old scores useless.

Usage:
    python scripts/make_splits.py
    python scripts/make_splits.py --test-frac 0.3 --seed 42 --out splits.json
"""

import argparse
import json
import random
from collections import defaultdict
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
DEFAULT_DATA = REPO / "benchmark_data"
STAGES = ["00_source_pdfs", "01_raw_docling", "02_post_processed"]


def doc_stems(data_dir: Path) -> list[str]:
    """Return doc names (no extension), checking every stage has the same set."""
    sets = {s: {p.stem for p in (data_dir / s).iterdir() if not p.name.startswith(".")} for s in STAGES}
    first = sets[STAGES[0]]
    for stage, stems in sets.items():
        if stems != first:
            missing = sorted(first ^ stems)
            raise SystemExit(f"{stage} doc set differs from {STAGES[0]}: {missing}")
    return sorted(first)


def company_id(stem: str) -> str:
    return stem.split("_", 1)[0]


def make_split(stems: list[str], test_frac: float, seed: int) -> dict:
    groups = defaultdict(list)
    for s in stems:
        groups[company_id(s)].append(s)

    companies = sorted(groups)
    random.Random(seed).shuffle(companies)

    target = round(test_frac * len(stems))
    test, dev = [], []
    for c in companies:
        # Add whole companies to test until the target doc count is reached.
        if len(test) + len(groups[c]) <= target:
            test.extend(groups[c])
        else:
            dev.extend(groups[c])

    return {
        "seed": seed,
        "test_frac": test_frac,
        "group_by": "company_id (filename prefix before first '_')",
        "n_dev": len(dev),
        "n_test": len(test),
        "dev": sorted(dev),
        "test": sorted(test),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, default=DEFAULT_DATA)
    ap.add_argument("--test-frac", type=float, default=0.3)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", type=Path, default=REPO / "splits.json")
    ap.add_argument("--force", action="store_true", help="overwrite an existing split file")
    args = ap.parse_args()

    if args.out.exists() and not args.force:
        raise SystemExit(f"{args.out} already exists; the split should stay fixed. Use --force to overwrite.")

    split = make_split(doc_stems(args.data), args.test_frac, args.seed)
    args.out.write_text(json.dumps(split, indent=2) + "\n")
    print(f"wrote {args.out}: {split['n_dev']} dev / {split['n_test']} test")


if __name__ == "__main__":
    main()
