"""Review decisions, saved as one small JSON file per document.

File: <data>/03_manual_refined/annotations/<doc>.json
{
  "doc": "<stem>",
  "base": "02_post_processed",
  "pictures": {
    "#/pictures/12": {
      "furniture": "logo" | "header_footer" | "decorative" | "other" | "none",
      "furniture_source": "group" | "single",
      "ungrouped": true,                  # marked as a wrong group member
      "caption_verdict": "correct" | "incorrect" | "intended" | "missing",
      "captions": ["#/texts/40"],         # only present once a caption fix is saved
      "caption_text": "Figure 2 ...",     # typed caption for text Docling has no item for
      "fixed": true,
      "note": "free text: why it changed",
      "label_checked": true,              # label double-checked in the Checks tab
      "updated": "2026-11-09T12:00:00"
    }
  }
}
Only pictures you have touched appear. Anything absent is still unreviewed.
"""

from __future__ import annotations

import json
import os
import threading
from datetime import datetime
from pathlib import Path

from . import CAPTION_VERDICTS, FURNITURE_CATEGORIES, NOT_FURNITURE

FURNITURE_VALUES = (*FURNITURE_CATEGORIES, NOT_FURNITURE)
EDITABLE_FIELDS = {"furniture", "furniture_source", "ungrouped", "caption_verdict", "captions", "caption_text", "fixed", "note", "label_checked"}


def validate(fields: dict) -> None:
    unknown = set(fields) - EDITABLE_FIELDS
    if unknown:
        raise ValueError(f"unknown fields: {sorted(unknown)}")
    if fields.get("furniture") not in (None, *FURNITURE_VALUES):
        raise ValueError(f"bad furniture value: {fields['furniture']}")
    if fields.get("caption_verdict") not in (None, *CAPTION_VERDICTS):
        raise ValueError(f"bad caption_verdict: {fields['caption_verdict']}")
    if "captions" in fields and not (
        isinstance(fields["captions"], list) and all(isinstance(c, str) for c in fields["captions"])
    ):
        raise ValueError("captions must be a list of refs")
    if "caption_text" in fields and not isinstance(fields["caption_text"], str):
        raise ValueError("caption_text must be a string")
    if "label_checked" in fields and fields["label_checked"] is not True:
        raise ValueError("label_checked must be true (or None to clear it)")


class AnnotationStore:
    def __init__(self, annotations_dir: Path):
        self.dir = annotations_dir
        self.dir.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self.docs: dict[str, dict[str, dict]] = {}
        for f in sorted(self.dir.glob("*.json")):
            self.docs[f.stem] = json.loads(f.read_text())["pictures"]

    def get(self, doc: str, ref: str) -> dict:
        return self.docs.get(doc, {}).get(ref, {})

    def doc(self, doc: str) -> dict[str, dict]:
        return self.docs.get(doc, {})

    def update(self, doc: str, ref: str, fields: dict) -> dict:
        """Merges fields into one picture's entry. A value of None removes that field."""
        return self.update_many([(doc, ref)], fields)[0]

    def update_many(self, keys: list[tuple[str, str]], fields: dict) -> list[dict]:
        return self.update_each([(doc, ref, fields) for doc, ref in keys])

    def update_each(self, updates: list[tuple[str, str, dict]]) -> list[dict]:
        """Like update, but each picture gets its own fields. Nothing is written if any of them is invalid."""
        for _, _, fields in updates:
            validate({k: v for k, v in fields.items() if v is not None})
        now = datetime.now().isoformat(timespec="seconds")
        out, touched = [], set()
        with self._lock:
            for doc, ref, fields in updates:
                entry = self.docs.setdefault(doc, {}).setdefault(ref, {})
                for k, v in fields.items():
                    if v is None:
                        entry.pop(k, None)
                    else:
                        entry[k] = v
                entry["updated"] = now
                out.append(dict(entry))
                touched.add(doc)
            for doc in touched:
                self._save(doc)
        return out

    def snapshot(self, keys: list[tuple[str, str]]) -> list[tuple[str, str, dict | None]]:
        """Copies of the current entries (None = no entry yet), for undo."""
        with self._lock:
            return [(doc, ref, dict(e) if (e := self.docs.get(doc, {}).get(ref)) is not None else None) for doc, ref in keys]

    def restore(self, snapshot: list[tuple[str, str, dict | None]]) -> None:
        """Puts entries back exactly as they were in the snapshot."""
        touched = set()
        with self._lock:
            for doc, ref, entry in snapshot:
                pics = self.docs.setdefault(doc, {})
                if entry is None:
                    pics.pop(ref, None)
                else:
                    pics[ref] = dict(entry)
                touched.add(doc)
            for doc in touched:
                self._save(doc)

    def _save(self, doc: str) -> None:
        path = self.dir / f"{doc}.json"
        tmp = path.with_suffix(".tmp")
        payload = {"doc": doc, "base": "02_post_processed", "pictures": self.docs[doc]}
        tmp.write_text(json.dumps(payload, indent=1, ensure_ascii=False))
        os.replace(tmp, path)
