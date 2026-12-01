"""Write the table-merging ground-truth files, one per doc, to 03_manual_refined/tables/.

Each file lists every candidate pair of the doc (src.benchmark.tables.candidate_pairs on
02_post_processed) with a merge decision:

    python scripts/make_table_labels.py                       # merge: null for every pair
    python scripts/make_table_labels.py --labels a.json ...   # fill decisions from label files

A label file maps "<9-digit doc id>@<DDMMYYYY_HHMMSS>|<table a>|<table b>" to {"merge": bool, "sure": bool, "why": str}.
Existing decisions in the output folder are kept unless --overwrite is given.
"""

from __future__ import annotations

import argparse
import gc
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from src.benchmark.tables import BASE_STAGE, candidate_pairs, json_files  # noqa: E402


def pair_id(doc: str, a: str, b: str) -> str:
    """Company id + the doc's date-time suffix: a company can have several docs."""
    return f"{doc[:9]}@{doc[-15:]}|{a}|{b}"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--data", type=Path, default=REPO / "benchmark_data")
    ap.add_argument("--labels", type=Path, nargs="*", default=[])
    ap.add_argument("--source", default="claude", help="recorded as each filled pair's 'source'")
    ap.add_argument("--overwrite", action="store_true")
    a = ap.parse_args()

    labels: dict[str, dict] = {}
    for f in a.labels:
        labels |= json.loads(f.read_text())
    out_dir = a.data / "03_manual_refined" / "tables"
    out_dir.mkdir(parents=True, exist_ok=True)

    used, total, missing = set(), 0, 0
    for doc, path in json_files(a.data / BASE_STAGE).items():
        base = json.loads(path.read_text())
        pairs = candidate_pairs(base)
        del base
        gc.collect()
        out = out_dir / f"{doc}.json"
        old = {}
        if out.exists() and not a.overwrite:
            old = {(p["a"], p["b"]): p for p in json.loads(out.read_text())["pairs"]}
        rows = []
        for p in pairs:
            key = (p["a"], p["b"])
            pid = pair_id(doc, *key)
            if key in old and isinstance(old[key].get("merge"), bool):
                row = old[key]
            elif pid in labels:
                lab = labels[pid]
                row = {**p, "merge": bool(lab["merge"]), "sure": bool(lab.get("sure", True)),
                       "source": a.source, "note": lab.get("why", "")}
            else:
                row = {**p, "merge": None}
                missing += 1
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
