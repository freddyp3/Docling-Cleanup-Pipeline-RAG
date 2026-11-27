"""Writes checklists for the review tool's Checks tab.

    python scripts/make_checklists.py [--data benchmark_data] [--splits splits.json]

Each list is one JSON file in <data>/03_manual_refined/checks/. Rewriting a list is safe: whether a
picture has been checked is saved in its annotation (label_checked), not in the list.

Lists:
- dev_other: every dev picture labelled "other" (mostly signatures), to confirm the label.
- signature_draft_errors: dev pictures the draft signature rule gets wrong. The rule and its
  numbers are the planning draft from 2026-11-19, kept as-is so the list matches what was
  discussed. They are not justified yet: Phase 1 of the v1 plan derives the real thresholds.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]

# Planning draft, not tuned. No word boundaries: "dated" also matches inside "Updated".
DRAFT_KEYWORDS = re.compile(
    r"signed|signature|P\.\s?Geo|P\.\s?Eng|Qualified Person|Dated|certificate|Date and Signature", re.I
)
DRAFT_W = (0.08, 0.60)  # picture width / page width
DRAFT_H = (0.015, 0.16)  # picture height / page height


def page_texts(doc: dict) -> dict[int, list[str]]:
    out: dict[int, list[str]] = {}
    for t in doc["texts"]:
        if t.get("prov"):
            out.setdefault(t["prov"][0]["page_no"], []).append(t["text"])
    return out


def geometry(doc: dict, pic: dict) -> tuple[int, float, float]:
    prov = pic["prov"][0]
    b = prov["bbox"]
    size = doc["pages"][str(prov["page_no"])]["size"]
    return prov["page_no"], (b["r"] - b["l"]) / size["width"], abs(b["t"] - b["b"]) / size["height"]


def keyword_hits(texts: list[str]) -> list[str]:
    """Each match with a little context, e.g. 'dated' in '…and Updated Mineral…'."""
    hits = []
    for s in texts:
        for m in DRAFT_KEYWORDS.finditer(s):
            ctx = s[max(0, m.start() - 20) : m.end() + 20].replace("\n", " ")
            hits.append(f"'{m.group(0)}' in '…{ctx}…'")
    return hits


def build(data: Path, dev: list[str]) -> dict[str, dict]:
    other_items, error_items = [], []
    for stem in dev:
        ann_file = data / "03_manual_refined" / "annotations" / f"{stem}.json"
        if not ann_file.exists():
            continue
        ann = json.loads(ann_file.read_text())["pictures"]
        doc = json.loads((data / "01_raw_docling" / f"{stem}.json").read_text())
        texts = page_texts(doc)
        for pic in doc["pictures"]:
            label = ann.get(pic["self_ref"], {}).get("furniture")
            if label not in ("other", "none"):
                continue
            page, w, h = geometry(doc, pic)
            hits = keyword_hits(texts.get(page, []))
            size_ok = DRAFT_W[0] <= w <= DRAFT_W[1] and DRAFT_H[0] <= h <= DRAFT_H[1]
            size = f"width {w:.0%} of page, height {h:.0%}"
            n_pages = len(doc["pages"])
            item = {"doc": stem, "ref": pic["self_ref"]}

            if label == "other":
                kw = f"page keywords: {'; '.join(hits[:3])}" if hits else "no signature keyword on the page"
                other_items.append({**item, "kind": "Labelled other", "why": f"p. {page}/{n_pages}, {size}, {kw}."})

            if label == "none" and hits and size_ok:
                error_items.append(
                    {
                        **item,
                        "kind": "False positive: draft rule removes a picture you labelled not furniture",
                        "why": f"Keyword match {hits[0]}; {size} is inside the draft size range.",
                    }
                )
            if label == "other" and not (hits and size_ok):
                reasons = []
                if not hits:
                    n = len(texts.get(page, []))
                    reasons.append("Docling found no text on this page" if n == 0 else f"none of the {n} text items on this page has a signature keyword")
                if not size_ok:
                    reasons.append(f"{size} is outside the draft range (width 8–60%, height 1.5–16%)")
                error_items.append(
                    {
                        **item,
                        "kind": "Missed: labelled other but the draft rule keeps it",
                        "why": "; ".join(reasons).capitalize() + ".",
                    }
                )

    return {
        "dev_other": {
            "title": "Dev: labelled other",
            "description": "Every dev picture labelled other. Confirm each one is a signature, seal or handwritten date, or change the label.",
            "items": other_items,
        },
        "signature_draft_errors": {
            "title": "Dev: draft signature rule errors",
            "description": "Dev pictures the draft signature rule (keywords on the page + size range) gets wrong: false positives and misses.",
            "items": error_items,
        },
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data", type=Path, default=REPO / "benchmark_data")
    ap.add_argument("--splits", type=Path, default=REPO / "splits.json")
    args = ap.parse_args()

    dev = json.loads(args.splits.read_text())["dev"]
    out_dir = args.data / "03_manual_refined" / "checks"
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, checklist in build(args.data, dev).items():
        path = out_dir / f"{name}.json"
        path.write_text(json.dumps(checklist, indent=1, ensure_ascii=False))
        print(f"[checks] {path} ({len(checklist['items'])} items)")


if __name__ == "__main__":
    main()
