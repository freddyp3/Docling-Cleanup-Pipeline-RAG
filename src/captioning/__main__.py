"""CLI for caption correction.

v1, the rules:
python -m src.captioning rules --split dev|test|all [--input 01_raw_docling] [--out 05_caption_v1]
  Ablation switches (each turns one rule off): --no-body-filter --no-side-pref --no-sure-first
  --no-share-groups --no-join --no-table-exclusion --no-short-titles --no-skip-notes --no-note-filter
  --no-repeat-filter --assignment greedy --fallback keep_all|none. --cross-page also looks
  for a caption on the page before or after (off by default). --identity writes the input captions back unchanged (round-trip check).

v2, the model:
python -m src.captioning features --split dev        # pair table -> <data>/features/captions_dev_pairs.csv
python -m src.captioning compare  --split dev        # models and features compared -> results/captions_v2/
python -m src.captioning run      --split dev|test   # corrected documents -> <data>/05_caption_v2/

`run --split dev` predicts each company with a model trained on the others. `run --split test` uses one model trained
on all of dev. Both save that final model to models/caption_v2.json in the repo (--model FILE to change it; with another --data
folder it goes to <data>/models/ instead, so a trial run can't overwrite the real model).
Common options: --data DIR (default benchmark_data), --splits FILE (default splits.json).
"""

from __future__ import annotations

import argparse
import json
import unicodedata
from collections import Counter
from pathlib import Path

from . import compare
from . import model as M
from .assign import Options, correct
from .compare import write_csv
from .pairs import FEATURES, TESTED
from .pdf_text import find_captions, read_pages

REPO = Path(__file__).resolve().parents[2]
DATA = REPO / "benchmark_data"


def nfc(s: str) -> str:
    return unicodedata.normalize("NFC", s)


def load_split(path: Path, split: str) -> list[str]:
    data = json.loads(path.read_text())
    docs = data["dev"] + data["test"] if split == "all" else data[split]
    return sorted(nfc(d) for d in docs)


def run(data: Path, split: str, input_stage: str, out_stage: str, splits: Path, opt: Options, log=print) -> Counter:
    in_dir = Path(input_stage) if Path(input_stage).is_absolute() else data / input_stage
    out_dir = Path(out_stage) if Path(out_stage).is_absolute() else data / out_stage
    files = {nfc(p.stem): p for p in sorted(in_dir.glob("*.json"))}
    docs = load_split(splits, split)
    missing = [d for d in docs if d not in files]
    if missing:
        raise SystemExit(f"{len(missing)} docs of split '{split}' not in {in_dir}: {missing[:3]}")
    out_dir.mkdir(parents=True, exist_ok=True)
    total: Counter = Counter()
    for d in docs:
        src = files[d]
        doc = json.loads(src.read_text())
        out, res = correct(doc, opt)
        (out_dir / src.name).write_text(json.dumps(out, ensure_ascii=False))
        total.update(res.stats)
    total["docs"] = len(docs)
    log(f"Split {split}: {len(docs)} docs, {in_dir.name} -> {out_dir}")
    log(f"  pictures {total['pictures']}, given a caption {total['with_caption']}, changed vs input {total['changed_vs_input']}")
    log("  per rule:")
    for k in (
        "candidates", "cand_short_titles", "cand_rejected_body_text", "cand_rejected_table",
        "cand_rejected_repeated", "cand_rejected_note", "joined_two_block",
        "assigned_sure", "assigned_proximity", "shared_group_caption", "fallback_kept_input",
    ):
        log(f"    {k:<26}{total[k]:>7}")
    return total


def run_v2(data: Path, split: str, input_stage: str, out_stage: str, splits: Path, model_path: Path, log=print) -> Counter:
    """Write the corrected documents and caption_v2_predictions.csv (one row per picture)."""
    in_dir, out_dir = data / input_stage, data / out_stage  # an absolute path replaces data
    files, docs, dev = {nfc(p.stem): p for p in sorted(in_dir.glob("*.json"))}, load_split(splits, split), load_split(splits, "dev")
    missing = [d for d in docs if d not in files]
    if missing:
        raise SystemExit(f"{len(missing)} docs of split '{split}' not in {in_dir}: {missing[:3]}")
    rows, _, hashes = M.load_rows(data, dev)
    final = M.fit([r for d in dev for r in rows[d]], training_docs=dev)
    log(f"[model] {final.save(model_path)}")
    model_for = {d: final for d in docs}
    if split == "dev":
        for train, held in M.folds(rows, hashes):
            model_for.update(dict.fromkeys(held, M.fit([r for d in train for r in rows[d]], training_docs=train)))
    out_dir.mkdir(parents=True, exist_ok=True)
    predictions, pdfs = [], M.pdf_files(data)
    for d in docs:
        pdf = find_captions(json.loads(files[d].read_text()), read_pages(pdfs[d]) if d in pdfs else [])
        fixed, preds = M.correct(pdf.doc, model_for[d], d, pdf=pdf)
        (out_dir / files[d].name).write_text(json.dumps(fixed, ensure_ascii=False))
        predictions += preds
    write_csv(out_dir / f"{M.MODEL_NAME}_predictions.csv", predictions, keep_other_docs=True)
    counts = Counter(p["decision"] for p in predictions)
    log(f"Split {split}: {len(docs)} docs, {in_dir.name} -> {out_dir}")
    log("  " + ", ".join(f"{k} {counts[k]}" for k in ("caption", "pass_on", "none", "not_a_figure")))
    return counts


def add_rules_args(ap: argparse.ArgumentParser) -> None:
    ap.add_argument("--split", choices=["dev", "test", "all"], required=True)
    ap.add_argument("--input", default="01_raw_docling", help="input stage folder, relative to --data or absolute")
    ap.add_argument("--out", default="05_caption_v1", help="output folder, relative to --data or absolute")
    ap.add_argument("--max-gap", type=float, default=Options.max_gap)
    ap.add_argument("--no-body-filter", action="store_true")
    ap.add_argument("--no-side-pref", action="store_true")
    ap.add_argument("--no-sure-first", action="store_true")
    ap.add_argument("--no-share-groups", action="store_true")
    ap.add_argument("--no-join", action="store_true")
    ap.add_argument("--no-table-exclusion", action="store_true")
    ap.add_argument("--no-short-titles", action="store_true")
    ap.add_argument("--no-skip-notes", action="store_true")
    ap.add_argument("--no-note-filter", action="store_true")
    ap.add_argument("--no-repeat-filter", action="store_true")
    ap.add_argument("--assignment", choices=["matching", "greedy"], default=Options.assignment)
    ap.add_argument("--fallback", choices=["keep", "keep_all", "none"], default=Options.fallback)
    ap.add_argument("--cross-page", action="store_true",
                    help="link a caption at the end of a page to the picture at the top of the next page")
    ap.add_argument("--identity", action="store_true", help="write the input captions back unchanged")


def rules_options(a: argparse.Namespace) -> Options:
    return Options(
        max_gap=a.max_gap,
        body_filter=not a.no_body_filter,
        side_pref=not a.no_side_pref,
        sure_first=not a.no_sure_first,
        share_groups=not a.no_share_groups,
        join_two_block=not a.no_join,
        exclude_tables=not a.no_table_exclusion,
        short_titles=not a.no_short_titles,
        skip_notes=not a.no_skip_notes,
        notes_not_captions=not a.no_note_filter,
        reject_repeated=not a.no_repeat_filter,
        assignment=a.assignment,
        fallback=a.fallback,
        cross_page=a.cross_page,
        identity=a.identity,
    )


def main() -> None:
    ap = argparse.ArgumentParser(prog="python -m src.captioning", description="Caption correction")
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--data", type=Path, default=DATA)
    common.add_argument("--splits", type=Path, default=REPO / "splits.json")
    sub = ap.add_subparsers(dest="cmd", required=True)
    add_rules_args(sub.add_parser("rules", parents=[common], help="v1: rules"))
    f = sub.add_parser("features", parents=[common], help="v2: one row of features per picture and candidate, as a CSV")
    f.add_argument("--split", choices=["dev"], default="dev", help="dev only: the rows carry the true captions")
    f.add_argument("--out", type=Path, default=None, help="default: <data>/features/captions_dev_pairs.csv")
    c = sub.add_parser("compare", parents=[common], help="v2: compare models, features and cutoffs on dev")
    c.add_argument("--split", choices=["dev"], default="dev", help="dev only: never compared on test")
    c.add_argument("--out", type=Path, default=REPO / "results" / "captions_v2")
    r = sub.add_parser("run", parents=[common], help="v2: write the corrected documents")
    r.add_argument("--split", choices=["dev", "test"], required=True)
    r.add_argument("--input", default="01_raw_docling", help="input stage folder, relative to --data or absolute")
    r.add_argument("--out", default="05_caption_v2", help="output folder, relative to --data or absolute")
    r.add_argument("--model", type=Path, default=None, help="where to save the final model (default: models/caption_v2.json)")
    a = ap.parse_args()
    if a.cmd == "rules":
        run(a.data, a.split, a.input, a.out, a.splits, rules_options(a))
    elif a.cmd == "features":
        rows, _, _ = M.load_rows(a.data, load_split(a.splits, "dev"))
        table = [{k: r[k] for k in ("doc", "page", "picture", "refs", "label", *FEATURES, *TESTED)} for d in rows for r in rows[d]]
        out = a.out or a.data / "features" / "captions_dev_pairs.csv"
        write_csv(out, table)
        print(f"[csv] {out} ({len(table)} pairs)")
    elif a.cmd == "compare":
        compare.run(a.data, load_split(a.splits, "dev"), a.out)
    else:
        home = REPO if a.data.resolve() == DATA else a.data
        run_v2(a.data, a.split, a.input, a.out, a.splits, a.model or home / "models" / f"{M.MODEL_NAME}.json")


if __name__ == "__main__":
    main()
