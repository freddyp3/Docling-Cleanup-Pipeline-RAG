"""Turns the review decisions into outputs.

- export_docling: 02 JSON + decisions -> full DoclingDocument JSONs in 03_manual_refined/docling/
- write_diff:     a Markdown list of every change from 02, for the diff write-up
"""

from __future__ import annotations

import json
import unicodedata
from collections import Counter
from pathlib import Path

from . import FURNITURE_CATEGORIES, NOT_FURNITURE
from .cache import doc_stems

CLASSIFICATION_PROVENANCE = "03_manual_refined"


def nfc(name: str) -> str:
    """Doc names with accents can be stored decomposed (NFD) in one folder and composed (NFC) in
    another, so names are compared in NFC."""
    return unicodedata.normalize("NFC", name)


def load_annotations(out_dir: Path) -> dict[str, dict[str, dict]]:
    """{doc name in NFC: decisions}"""
    ann_dir = out_dir / "annotations"
    if not ann_dir.is_dir():
        return {}
    return {nfc(f.stem): json.loads(f.read_text())["pictures"] for f in sorted(ann_dir.glob("*.json"))}


def apply_decisions(doc: dict, decisions: dict[str, dict]) -> dict:
    """Applies decisions to a DoclingDocument dict in place and returns it.

    - furniture category -> content_layer "furniture" + a classification annotation
    - "none"             -> content_layer "body"
    - saved caption fix  -> captions replaced; a typed caption (caption_text) becomes a new
                            caption text item, without provenance, appended to them
    Pictures without a decision keep their 02 values.
    """
    for pic in doc["pictures"]:
        e = decisions.get(pic["self_ref"])
        if not e:
            continue
        furn = e.get("furniture")
        anns = [a for a in pic.get("annotations", []) if a.get("provenance") != CLASSIFICATION_PROVENANCE]
        if furn in FURNITURE_CATEGORIES:
            pic["content_layer"] = "furniture"
            anns.append(
                {
                    "kind": "classification",
                    "provenance": CLASSIFICATION_PROVENANCE,
                    "predicted_classes": [{"class_name": furn, "confidence": 1.0}],
                }
            )
        elif furn == NOT_FURNITURE:
            pic["content_layer"] = "body"
        pic["annotations"] = anns
        if e.get("fixed"):
            pic["captions"] = [{"$ref": r} for r in e.get("captions", [])]
            if e.get("caption_text"):
                ref = add_typed_caption(doc, pic, e["caption_text"])
                pic["captions"].append({"$ref": ref})
    return doc


def add_typed_caption(doc: dict, pic: dict, text: str) -> str:
    """Adds a typed caption as a new caption TextItem under the picture and returns its ref.
    It has no provenance: the text is not a region Docling found on the page."""
    ref = f"#/texts/{len(doc['texts'])}"
    doc["texts"].append(
        {
            "self_ref": ref,
            "parent": {"$ref": pic["self_ref"]},
            "children": [],
            "content_layer": "body",
            "label": "caption",
            "prov": [],
            "orig": text,
            "text": text,
        }
    )
    pic.setdefault("children", []).append({"$ref": ref})
    return ref


def export_docling(data_dir: Path, include_unreviewed: bool = False, log=print) -> int:
    out_dir = data_dir / "03_manual_refined"
    annotations = load_annotations(out_dir)
    target = out_dir / "docling"
    target.mkdir(parents=True, exist_ok=True)
    n = 0
    for stem in doc_stems(data_dir):
        if nfc(stem) not in annotations and not include_unreviewed:
            continue
        doc = json.loads((data_dir / "02_post_processed" / f"{stem}.json").read_text())
        apply_decisions(doc, annotations.get(nfc(stem), {}))
        (target / f"{stem}.json").write_text(json.dumps(doc))
        n += 1
        log(f"[export] {stem}")
    return n


def _text_by_ref(doc: dict) -> dict[str, dict]:
    return {t["self_ref"]: t for t in doc["texts"]}


def _caption_str(texts: dict[str, dict], refs: list[str], typed: str = "") -> str:
    parts = [f'"{texts[r]["text"][:120]}"' if r in texts else r for r in refs]
    if typed:
        parts.append(f'typed "{typed[:120]}"')
    return " | ".join(parts) or "(none)"


def _cell(s: str) -> str:
    return s.replace("|", "\\|").replace("\n", " ")


def write_diff(data_dir: Path, log=print) -> Path:
    out_dir = data_dir / "03_manual_refined"
    annotations = load_annotations(out_dir)
    totals: Counter = Counter()
    sections: list[str] = []

    for stem in doc_stems(data_dir):
        decisions = annotations.get(nfc(stem))
        if not decisions:
            continue
        doc = json.loads((data_dir / "02_post_processed" / f"{stem}.json").read_text())
        texts = _text_by_ref(doc)
        rows = []
        cats: Counter = Counter()
        for pic in doc["pictures"]:
            e = decisions.get(pic["self_ref"])
            if not e:
                continue
            page = pic["prov"][0]["page_no"]
            note = _cell(e.get("note", ""))
            furn = e.get("furniture")
            if furn:
                totals["furniture_decided"] += 1
            if furn in FURNITURE_CATEGORIES:
                cats[furn] += 1
                totals[f"category:{furn}"] += 1
            if furn in FURNITURE_CATEGORIES and pic["content_layer"] == "body":
                rows.append(f"| {page} | `{pic['self_ref']}` | body → furniture ({furn}) | {note} |")
                totals["body_to_furniture"] += 1
            elif furn == NOT_FURNITURE and pic["content_layer"] == "furniture":
                rows.append(f"| {page} | `{pic['self_ref']}` | furniture → body | {note} |")
                totals["furniture_to_body"] += 1
            if e.get("ungrouped"):
                totals["ungrouped"] += 1
            verdict = e.get("caption_verdict")
            if verdict:
                totals[f"verdict:{verdict}"] += 1
            if e.get("fixed"):
                old = [c["$ref"] for c in pic["captions"]]
                new = e.get("captions", [])
                typed = e.get("caption_text", "")
                if old != new or typed:
                    change = f"caption {_cell(_caption_str(texts, old))} → {_cell(_caption_str(texts, new, typed))}"
                    rows.append(f"| {page} | `{pic['self_ref']}` | {change} | {note} |")
                    totals["caption_changed"] += 1
            elif verdict in ("incorrect", "missing"):
                rows.append(f"| {page} | `{pic['self_ref']}` | caption marked {verdict}, not fixed yet | {note} |")
                totals["caption_unfixed"] += 1

        reviewed = sum(1 for e in decisions.values() if e.get("furniture"))
        head = f"## {stem}\n\n{reviewed}/{len(doc['pictures'])} pictures have a furniture decision. "
        head += "Categories: " + (", ".join(f"{k} {v}" for k, v in sorted(cats.items())) or "none") + ".\n"
        table = "\n| Page | Picture | Change | Why |\n|---|---|---|---|\n" + "\n".join(rows) if rows else "\nNo changes from 02.\n"
        sections.append(head + table)

    summary = [
        "# Diff: 02_post_processed → 03_manual_refined",
        "",
        "Generated by `python -m src.review_tool diff`. Edit the notes in the review tool, not here: this file is overwritten.",
        "",
        "| Change | Count |",
        "|---|---|",
    ]
    for k in sorted(totals):
        summary.append(f"| {k} | {totals[k]} |")
    path = out_dir / "DIFF.md"
    out_dir.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(summary) + "\n\n" + "\n\n".join(sections) + "\n")
    log(f"[diff] wrote {path}")
    return path
