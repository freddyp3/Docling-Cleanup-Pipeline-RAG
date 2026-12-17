"""CLI for table merging v1.

python -m src.merging features --split dev [--out CSV]
python -m src.merging tune --split dev [--out DIR]
python -m src.merging train --split dev
python -m src.merging run --split dev|test [--out DIR]
python -m src.merging view --split dev --out FILE.html [--stage DIR] [--doc TEXT] [--pages A-B]
                           [--only-different-columns] [--limit N]

`run --split dev` writes leave-one-company-out predictions; `run --split test` fits the final model on all
of dev, saves it and applies it to test; `train` only fits and saves it. It's saved to models/merge_v1.json in the
repo (with another --data folder to <data>/models/, so a trial run can't overwrite the real model).
Common options: --data DIR (default benchmark_data), --splits FILE (default splits.json).
"""

from __future__ import annotations

import argparse
import csv
import gc
import json
from pathlib import Path

from src.benchmark.tables import BASE_STAGE, json_files, load_splits

from . import model as M
from . import view
from .apply import merge_chains, merge_note
from .features import FEATURES

REPO = Path(__file__).resolve().parents[2]
STAGE = f"06_{M.MODEL_NAME}"  # output folder under <data>
ID_COLS = ["doc", "a", "b", "page_a", "page_b", "label"]
OUT_COLS = ID_COLS + ["p_merge", "decision", "evidence_same", "evidence_diff", "top_same", "top_diff"] + FEATURES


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


def train(data: Path, dev: list[str], path: Path) -> M.Model:
    """The final model: fitted on all of dev, and saved."""
    rows, _ = M.load_rows(data, dev)
    m = M.fit([r for d in dev for r in rows[d]], dev)
    print(f"[model] {m.save(path)}")
    return m


def page_range(s: str) -> range:
    """'131-132' -> range(131, 133); '131' -> range(131, 132)"""
    first, _, last = s.partition("-")
    return range(int(first), int(last or first) + 1)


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
    t.add_argument("--out", type=Path, default=None, help="default: <data>/features/merge_tuning/")
    n = sub.add_parser("train", help="fit the final model on all of dev and save it")
    n.add_argument("--split", choices=("dev",), default="dev", help="dev only: never trained on test")
    r = sub.add_parser("run", help="predict and write one merged DoclingDocument JSON per doc")
    r.add_argument("--split", choices=("dev", "test"), required=True)
    r.add_argument("--out", type=Path, default=None, help=f"default: <data>/{STAGE}")
    v = sub.add_parser("view", help="HTML page: the pieces Docling found next to the merged table")
    v.add_argument("--split", choices=("dev", "test"), default="dev", help="look at dev while the method can still change")
    v.add_argument("--stage", default=STAGE, help=f"stage folder, relative to --data or absolute (default {STAGE})")
    v.add_argument("--doc", default="", help="only docs with this text in their name")
    v.add_argument("--pages", type=page_range, default=None, metavar="A-B",
                   help="only tables on these pages; their pieces on other pages are folded to one line")
    v.add_argument("--only-different-columns", action="store_true", help="only tables whose pieces have different column counts")
    v.add_argument("--limit", type=int, default=None, metavar="N", help="stop after N merged tables")
    v.add_argument("--out", type=Path, required=True, metavar="FILE.html")
    a = ap.parse_args()

    splits = load_splits(a.splits)
    home = REPO if a.data.resolve() == REPO / "benchmark_data" else a.data
    model_path = home / "models" / f"{M.MODEL_NAME}.json"
    if a.cmd == "train":
        train(a.data, splits["dev"], model_path)
        return

    if a.cmd == "view":
        n = view.build(a.data, a.stage, splits[a.split], a.out, a.doc, a.pages, a.only_different_columns, a.limit)
        print(f"[html] {n} merged tables -> {a.out}")
        return

    if a.cmd == "features":
        rows, _ = M.load_rows(a.data, splits[a.split])
        out = a.out or a.data / "features" / f"tables_{a.split}_features.csv"
        write_csv(out, [r for d in rows for r in rows[d]], ID_COLS + FEATURES)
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
                s = M.pair_scores(M.cross_validate(rows, hashes, th))
                lines.append(f"{mm},{keep},{s['tp']},{s['fp']},{s['fn']},{fmt(s['precision'])},{fmt(s['recall'])},{fmt(s['f1'])},{s['pass_on']}")
                print(lines[-1])
                key = (s["f1"] or 0, -abs(mm - 0.5), -s["pass_on"])
                if best is None or key > best[0]:
                    best = (key, th, s)
        out = (a.out or a.data / "features" / "merge_tuning") / "tuning_dev.csv"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text("\n".join(lines) + "\n")
        print(f"best by F1 (ties: merge_min closest to 0.5, fewer pass_on): {best[1]} F1 {fmt(best[2]['f1'])}")
        print(f"[csv] {out}")
        return

    # run
    docs = splits[a.split]
    out_dir = a.out or a.data / STAGE
    if a.split == "dev":
        rows, hashes = M.load_rows(a.data, docs)
        preds = M.cross_validate(rows, hashes)
        print("[cv] leave-one-company-out")
    else:
        m = train(a.data, splits["dev"], model_path)
        rows, _ = M.load_rows(a.data, docs)
        preds = [p for d in docs for p in M.predict(m, rows[d])]
    summary(preds)
    chains = M.chains_from(preds)
    base_files = json_files(a.data / BASE_STAGE)
    out_dir.mkdir(parents=True, exist_ok=True)
    notes = []
    for doc in docs:
        d = merge_chains(json.loads(base_files[doc].read_text()), chains.get(doc, []))
        (out_dir / f"{doc}.json").write_text(json.dumps(d, indent=2))
        notes += [n for t in d["tables"] if (n := merge_note(t))]
        del d
        gc.collect()
    print(f"merged tables: {len(notes)}, {sum(n['columns_differ'] for n in notes)} from pieces with different column counts")
    write_csv(out_dir / "merge_v1_predictions.csv", preds, OUT_COLS, keep_other_docs=True)
    print(f"[out] {len(docs)} docs -> {out_dir}")


if __name__ == "__main__":
    main()
