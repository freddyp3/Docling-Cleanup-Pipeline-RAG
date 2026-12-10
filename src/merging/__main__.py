"""CLI for table merging v1.

python -m src.merging features --split dev [--out CSV]
python -m src.merging tune --split dev --variant base|rule|lotfeat [--out DIR]
python -m src.merging run --split dev|test --variant base|rule|lotfeat [--out DIR]

`run --split dev` writes leave-one-company-out predictions; `run --split test` fits the final model on all
of dev, saves it to <data>/models/merge_v1_<variant>.json and applies it to test.
Common options: --data DIR (default benchmark_data), --splits FILE (default splits.json).
"""

from __future__ import annotations

import argparse
import csv
import gc
import json
from collections import Counter
from pathlib import Path

from src.benchmark.tables import BASE_STAGE, json_files, load_splits

from . import model as M
from .apply import merge_chains
from .features import BASE_FEATURES
from .lot import LOT_FEATURES

ID_COLS = ["doc", "a", "b", "page_a", "page_b", "label"]
OUT_COLS = ID_COLS + ["p_merge", "decision", "decided_by", "evidence_same", "evidence_diff", "top_same", "top_diff",
                      "lot_rule", "lot_why"] + BASE_FEATURES + LOT_FEATURES


def fmt(x) -> str:
    return "—" if x is None else f"{x:.3f}"


def write_csv(path: Path, rows: list[dict], cols: list[str], keep_other_docs: bool = False) -> None:
    """Write rows; with keep_other_docs, rows of docs not in this run are kept (dev and test runs share a file)."""
    old = []
    if keep_other_docs and path.is_file():
        docs = {r["doc"] for r in rows}
        with path.open() as f:
            old = [r for r in csv.DictReader(f) if r["doc"] not in docs]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        w.writerows(old + rows)


def summary(preds: list[dict], log=print) -> None:
    s = M.pair_scores(preds)
    log(f"pairs {len(preds)} ({s['n']} labelled) · TP {s['tp']} FP {s['fp']} FN {s['fn']} · "
        f"P {fmt(s['precision'])} R {fmt(s['recall'])} F1 {fmt(s['f1'])} · pass_on {s['pass_on']}")
    by = Counter(p["decided_by"] for p in preds)
    log("decided by: " + ", ".join(f"{k} {v}" for k, v in sorted(by.items())))
    rule = [p for p in preds if p["decided_by"] == "rule"]
    if rule:
        lab = [p for p in rule if isinstance(p["label"], bool)]
        ok = sum((p["decision"] == "merge") == p["label"] for p in lab)
        log(f"rule-only: {len(rule)} pairs, {ok}/{len(lab)} labelled correct; "
            + ", ".join(f"{k} {v}" for k, v in Counter(p["decision"] for p in rule).items()))
    edge = sum(p["lot_new_not_b"] for p in preds)
    log(f"edge case (listed table starts on p+1 but B isn't it): {edge} pairs")


def main() -> None:
    ap = argparse.ArgumentParser(prog="python -m src.merging", description="Table merging v1")
    ap.add_argument("--data", type=Path, default=Path("benchmark_data"))
    ap.add_argument("--splits", type=Path, default=Path("splits.json"))
    sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("features", help="one row of features per candidate pair, as a CSV")
    f.add_argument("--split", choices=("dev", "test", "all"), default="dev")
    f.add_argument("--out", type=Path, default=None, help="default: <data>/features/tables_<split>_features.csv")
    t = sub.add_parser("tune", help="sweep merge_min / keep_below on the dev out-of-fold probabilities")
    t.add_argument("--split", choices=("dev",), default="dev", help="dev only: never run on test")
    t.add_argument("--variant", choices=tuple(M.VARIANTS), default="base")
    t.add_argument("--out", type=Path, default=None, help="default: <data>/features/merge_tuning/")
    r = sub.add_parser("run", help="predict and write one merged DoclingDocument JSON per doc")
    r.add_argument("--split", choices=("dev", "test"), required=True)
    r.add_argument("--variant", choices=tuple(M.VARIANTS), required=True)
    r.add_argument("--out", type=Path, default=None, help="default: <data>/06_merge_v1_<variant>")
    a = ap.parse_args()

    splits = load_splits(a.splits)
    if a.cmd == "features":
        rows, _ = M.load_rows(a.data, splits[a.split])
        out = a.out or a.data / "features" / f"tables_{a.split}_features.csv"
        write_csv(out, [r for d in rows for r in rows[d]], ID_COLS + ["lot_rule", "lot_why"] + BASE_FEATURES + LOT_FEATURES)
        print(f"[csv] {out}")
        return

    if a.cmd == "tune":
        rows, hashes = M.load_rows(a.data, splits["dev"])
        lines = ["merge_min,keep_below,tp,fp,fn,precision,recall,f1,pass_on"]
        best = None
        for keep in (0.1, 0.2, 0.3, 0.4):
            for mm in (0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9):
                if keep > mm:
                    continue
                th = {"merge_min": mm, "keep_below": keep}
                s = M.pair_scores(M.cross_validate(rows, hashes, a.variant, th))
                lines.append(f"{mm},{keep},{s['tp']},{s['fp']},{s['fn']},{fmt(s['precision'])},{fmt(s['recall'])},{fmt(s['f1'])},{s['pass_on']}")
                print(lines[-1])
                key = (s["f1"] or 0, -abs(mm - 0.5), -s["pass_on"])
                if best is None or key > best[0]:
                    best = (key, th, s)
        out = a.out or a.data / "features" / "merge_tuning"
        out.mkdir(parents=True, exist_ok=True)
        (out / f"tuning_{a.variant}_dev.csv").write_text("\n".join(lines) + "\n")
        print(f"best by F1 (ties: merge_min closest to 0.5, fewer pass_on): {best[1]} F1 {fmt(best[2]['f1'])}")
        print(f"[csv] {out / f'tuning_{a.variant}_dev.csv'}")
        return

    # run
    docs = splits[a.split]
    out_dir = a.out or a.data / f"06_merge_v1_{a.variant}"
    if a.split == "dev":
        rows, hashes = M.load_rows(a.data, docs)
        preds = M.cross_validate(rows, hashes, a.variant)
        print(f"[cv] leave-one-company-out, variant {a.variant}")
    else:
        dev_rows, _ = M.load_rows(a.data, splits["dev"])
        m = M.fit([r for d in dev_rows for r in dev_rows[d]], a.variant, splits["dev"])
        path = m.save(a.data / "models" / f"{M.MODEL_NAME}_{a.variant}.json")
        print(f"[model] {path}")
        rows, _ = M.load_rows(a.data, docs)
        preds = [p for d in docs for p in M.predict(m, rows[d])]
    summary(preds)
    chains = M.chains_from(preds)
    base_files = json_files(a.data / BASE_STAGE)
    out_dir.mkdir(parents=True, exist_ok=True)
    for doc in docs:
        d = json.loads(base_files[doc].read_text())
        (out_dir / f"{doc}.json").write_text(json.dumps(merge_chains(d, chains.get(doc, [])), indent=2))
        del d
        gc.collect()
    write_csv(out_dir / "merge_v1_predictions.csv", preds, OUT_COLS, keep_other_docs=True)
    print(f"[out] {len(docs)} docs -> {out_dir}")


if __name__ == "__main__":
    main()
