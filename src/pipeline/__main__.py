"""CLI for the end-to-end pipeline: figure filtering -> caption correction -> table merging.

python -m src.pipeline --file report.json [--out report_clean.json]   # any raw Docling JSON
python -m src.pipeline --file report.json --pdf report.pdf            # also uses captions from the PDF that Docling didn't read
python -m src.pipeline --file report.json --pdf report.pdf --cascade  # and Claude reads those that are only in an image
python -m src.pipeline --split dev|test [--out DIR]                   # the benchmark documents -> <data>/07_pipeline/

--file and --split test use the trained models in models/. --split dev trains its own, so that every document is cleaned by
models that never saw its company.
Options for --split: --data DIR (default benchmark_data), --splits FILE (default splits.json).

--cascade (with --file or --split) also asks Claude, and a small local vision model before it if that is switched on, about
everything that the three logistic regressions aren't sure about. It needs the settings in src/config.py. Without it, no
setting is read.
"""

from __future__ import annotations

import argparse
import gc
import json
import time
from pathlib import Path
from typing import TYPE_CHECKING

from src.benchmark.tables import json_files, load_splits

from .folds import company_models
from .steps import Models, clean

if TYPE_CHECKING:
    from src.cascade.cascade import Cascade

REPO = Path(__file__).resolve().parents[2]
KINDS = {"header_footer": "page headers / footers", "logo": "logos", "other": "signatures / seals", "decorative": "decorative"}
TIERS = {"vlm": "local model", "frontier": "frontier model"}


def read_document(path: Path) -> dict:
    if not path.is_file():
        raise SystemExit(f"file not found: {path}")
    try:
        doc = json.loads(path.read_text(encoding="utf-8"))
    except ValueError:  # not JSON, or not even text
        raise SystemExit(f"not a JSON file: {path} (the input is the JSON that Docling writes, not the PDF)") from None
    if not isinstance(doc, dict) or doc.get("schema_name") != "DoclingDocument":
        raise SystemExit(f"not a DoclingDocument: {path} (the input is the JSON that Docling writes)")
    return doc


def clean_file(path: Path, out: Path, models: Models, cascade: Cascade | None = None, pdf: Path | None = None) -> dict:
    """Read, clean and write one document (same formatting as Docling's own JSON), and print what was done."""
    start = time.perf_counter()
    doc = read_document(path)
    cleaned, summary = clean(doc, models, cascade, pdf) if cascade is not None or pdf is not None else clean(doc, models)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(cleaned, indent=2), encoding="utf-8")
    print(f"{path.name}: {summary['pages']} pages, {time.perf_counter() - start:.1f} s\n{report(summary)}")
    if no_image := sum(not (p.get("image") or {}).get("uri", "").startswith("data:") for p in doc["pictures"]):
        print(f"  Note:     {no_image} pictures have no image in this JSON, so more logos can stay in (see src/pipeline/README.md)")
    return summary


def report(s: dict, show_pages: bool = True) -> str:
    """The summary in plain words."""

    def count(pages: list[int]) -> str:
        where = ", ".join(str(p) for p in dict.fromkeys(pages))
        return f"{len(pages)} (page {where})" if pages and show_pages else str(len(pages))

    removed = {name: s[f"removed_{kind}"] for kind, name in KINDS.items()}
    cascade, read = [], []
    if "pdf_captions" in s:
        read.append(f"            from the PDF, because Docling didn't read them well: {count(s['pdf_captions'])}")
    if "asked_vlm" in s:
        cascade = [f"{name}: asked {s[f'asked_{t}']}, solved {s[f'solved_{t}']}, failed {s[f'failed_{t}']}" for t, name in TIERS.items()]
        read.append(f"            read from the page by the frontier model, please check: {count(s['read_captions'])}")
        cascade.append(f"answers remembered from before: {s['remembered']}")
    return "\n".join([
        f"  Pictures: {sum(removed.values())} of {s['pictures']} removed: " + ", ".join(f"{n} {name}" for name, n in removed.items()),
        f"            not sure, so kept: {count(s['unsure_pictures'])}",
        f"  Captions: {s['captions_changed']} changed",
        f"            given, but not sure: {count(s['unsure_captions'])}",
        *read,
        f"  Tables:   {s['tables']} before, {s['tables_after']} after: {s['pieces_joined']} pieces joined into {s['joined_tables']}",
        f"            not sure, so left apart: {count(s['unsure_tables'])}",
        f"            joined, but the pieces have different column counts: {count(s['uneven_tables'])}",
        *[f"  {'Models:' if i == 0 else '':<10}{line}" for i, line in enumerate(cascade)],
    ])


def clean_split(data: Path, splits: Path, split: str, out: Path, cascade: Cascade | None = None) -> None:
    files, docs = json_files(data / "01_raw_docling"), load_splits(splits)[split]
    if missing := [d for d in docs if d not in files]:
        raise SystemExit(f"{len(missing)} documents of split '{split}' are not in {data / '01_raw_docling'}: {missing[:3]}")
    if split == "dev":
        print("Training: each company's documents get models trained on the other companies ...")
        models_of = company_models(data, docs)
    else:
        models_of = dict.fromkeys(docs, Models.load())
    summaries, pdfs = [], data / "00_source_pdfs"
    for d in docs:
        summaries.append(clean_file(files[d], out / files[d].name, models_of[d], cascade, pdfs / f"{d}.pdf" if (pdfs / f"{d}.pdf").is_file() else None))
        gc.collect()
    kinds = {k: type(v) for s in summaries for k, v in s.items()}  # not every document has a PDF
    total = {k: sum((s.get(k, kind()) for s in summaries), kind()) for k, kind in kinds.items()}
    print(f"\nAll {len(docs)} documents, {total['pages']} pages -> {out}\n{report(total, show_pages=False)}")


def load_cascade() -> Cascade:
    """Imported here, so that the pipeline without --cascade needs no .env and none of the cascade's packages."""
    from src.cascade.cascade import Cascade
    from src.config import Settings

    settings = Settings.load()
    if not (settings.vlm_enabled or settings.frontier_enabled):
        raise SystemExit("--cascade has no model to ask: set VLM_ENABLED or FRONTIER_ENABLED to true")
    return Cascade.from_settings(settings)


def main() -> None:
    ap = argparse.ArgumentParser(prog="python -m src.pipeline", description="Raw Docling output in, cleaned document out")
    what = ap.add_mutually_exclusive_group(required=True)
    what.add_argument("--file", type=Path, help="one raw Docling JSON")
    what.add_argument("--split", choices=["dev", "test"], help="the benchmark documents of this split")
    ap.add_argument("--out", type=Path, default=None, help="default: <file>_clean.json next to the input, or <data>/07_pipeline")
    ap.add_argument("--data", type=Path, default=REPO / "benchmark_data")
    ap.add_argument("--splits", type=Path, default=REPO / "splits.json")
    ap.add_argument("--cascade", action="store_true", help="ask other models about everything that is unsure (see src/config.py)")
    ap.add_argument("--pdf", type=Path, help="with --file: the report, for captions that Docling didn't read well (needs poppler)")
    a = ap.parse_args()
    if a.pdf and not a.file:
        ap.error("--pdf needs --file")
    if a.pdf and not a.pdf.is_file():
        ap.error(f"file not found: {a.pdf}")
    if a.split:
        return clean_split(a.data, a.splits, a.split, a.out or a.data / "07_pipeline", load_cascade() if a.cascade else None)
    out = a.out or a.file.with_name(f"{a.file.stem}_clean.json")
    if out.resolve() == a.file.resolve():
        ap.error("--out would overwrite the input")
    clean_file(a.file, out, Models.load(), load_cascade() if a.cascade else None, a.pdf)
    print(f"-> {out}")


if __name__ == "__main__":
    main()
