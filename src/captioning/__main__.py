"""CLI for caption correction v1.

python -m src.captioning --split dev|test|all [--input 01_raw_docling] [--out 05_caption_v1] [--data benchmark_data]

Ablation switches (each turns one rule off): --no-body-filter --no-side-pref --no-sure-first
--no-share-groups --no-join --no-table-exclusion --no-short-titles --no-skip-notes --no-note-filter
--no-repeat-filter --assignment greedy --fallback keep_all|none. --cross-page turns on an
experimental rule (off by default). --identity writes the input
captions back unchanged (round-trip check).
"""

from __future__ import annotations

import argparse
import json
import unicodedata
from collections import Counter
from pathlib import Path

from .assign import Options, correct

REPO = Path(__file__).resolve().parents[2]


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


def main() -> None:
    ap = argparse.ArgumentParser(prog="python -m src.captioning", description="Caption correction v1")
    ap.add_argument("--split", choices=["dev", "test", "all"], required=True)
    ap.add_argument("--input", default="01_raw_docling", help="input stage folder, relative to --data or absolute")
    ap.add_argument("--out", default="05_caption_v1", help="output folder, relative to --data or absolute")
    ap.add_argument("--data", type=Path, default=REPO / "benchmark_data")
    ap.add_argument("--splits", type=Path, default=REPO / "splits.json")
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
                    help="experimental: link a caption at the end of a page to the picture at the top of the next page")
    ap.add_argument("--identity", action="store_true", help="write the input captions back unchanged")
    a = ap.parse_args()
    opt = Options(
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
    run(a.data, a.split, a.input, a.out, a.splits, opt)


if __name__ == "__main__":
    main()
