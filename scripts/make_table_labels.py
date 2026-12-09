"""Write the table-merging ground-truth files, one per doc, to 03_manual_refined/tables/.

Each file lists every candidate pair of the doc (src.benchmark.tables.candidate_pairs on
02_post_processed, leaving out the tables in 03_manual_refined/tables_not_data.json). "merge" is the reviewer's decision (null until reviewed in the review tool's
Tables tab); "suggestion" is an optional pre-label shown there, never used as ground truth.

    python scripts/make_table_labels.py                       # write / refresh the candidate pairs
    python scripts/make_table_labels.py --labels a.json ...   # also set suggestions from label files

A label file maps "<9-digit doc id>@<DDMMYYYY_HHMMSS>|<table a>|<table b>" to {"merge": bool, "sure": bool, "why": str}.
Existing decisions, notes and suggestions are always kept; --labels replaces suggestions only.
"""

from __future__ import annotations

import argparse
import gc
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from src.benchmark.tables import BASE_STAGE, NOT_DATA_FILE, candidate_pairs, json_files, load_not_data  # noqa: E402


def pair_id(doc: str, a: str, b: str) -> str:
    """Company id + the doc's date-time suffix: a company can have several docs."""
    return f"{doc[:9]}@{doc[-15:]}|{a}|{b}"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--data", type=Path, default=REPO / "benchmark_data")
    ap.add_argument("--labels", type=Path, nargs="*", default=[])
    ap.add_argument("--source", default="claude", help="recorded as each suggestion's 'source'")
    a = ap.parse_args()

    labels: dict[str, dict] = {}
    for f in a.labels:
        labels |= json.loads(f.read_text())
    out_dir = a.data / "03_manual_refined" / "tables"
    not_data = load_not_data(a.data / "03_manual_refined" / NOT_DATA_FILE)
    out_dir.mkdir(parents=True, exist_ok=True)

    used, total, missing = set(), 0, 0
    for doc, path in json_files(a.data / BASE_STAGE).items():
        base = json.loads(path.read_text())
        pairs = candidate_pairs(base, not_data.get(doc, set()))
        del base
        gc.collect()
        out = out_dir / f"{doc}.json"
        old = {}
        if out.exists():
            old = {(p["a"], p["b"]): p for p in json.loads(out.read_text())["pairs"]}
        rows = []
        for p in pairs:
            key = (p["a"], p["b"])
            pid = pair_id(doc, *key)
            row = {**p, "merge": None, **old.get(key, {})}
            if pid in labels:
                lab = labels[pid]
                row["suggestion"] = {"merge": bool(lab["merge"]), "sure": bool(lab.get("sure", True)),
                                     "why": lab.get("why", ""), "source": a.source}
            missing += not isinstance(row["merge"], bool)
            used.add(pid)
            rows.append(row)
        total += len(rows)
        out.write_text(json.dumps({"doc": doc, "base": BASE_STAGE, "pairs": rows}, indent=1, ensure_ascii=False) + "\n")

    unknown = set(labels) - used
    print(f"{total} candidate pairs written to {out_dir}, {missing} without a decision")
    if unknown:
        print(f"warning: {len(unknown)} labels match no candidate pair, e.g. {sorted(unknown)[:3]}")


if __name__ == "__main__":
    main()
