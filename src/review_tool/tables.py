"""Table merging review: is table B (top of page p + 1) the continuation of table A (end of page p)?

Candidate pairs come from src.benchmark.tables.candidate_pairs on 02_post_processed, without the tables
listed in 03_manual_refined/tables_not_data.json (not data tables). Decisions are
saved in 03_manual_refined/tables/<doc>.json, the benchmark's ground truth:

    {"doc", "base": "02_post_processed",
     "pairs": [{"a", "b", "page_a", "page_b", "merge": true | false | null,
                "source": "manual", "updated", "note", "suggestion": {"merge", "sure", "why", "source"}}]}

"suggestion" is a pre-label (scripts/make_table_labels.py --labels); it is shown, never saved as a decision.
scripts/flag_table_pairs.py adds "rule" to every pair, decides the pairs where the rule and a sure
suggestion agree (source "auto"), and gives the others a "flag" with the reason.
A slim per-doc cache (.review_cache/tables/<doc>.json) keeps what the tab shows, so 02 is read once.
"""

from __future__ import annotations

import gc
import json
import os
import unicodedata
from datetime import datetime
from pathlib import Path

from src.benchmark.tables import NOT_DATA_FILE, candidate_pairs, load_not_data, reading_order

from .cache import to_topleft

TABLES_CACHE_VERSION = 2
CELL_CHARS = 30
ROWS_SHOWN = 3


def _rows(table: dict) -> list[list[str]]:
    return [[c.get("text", "")[:CELL_CHARS] for c in row] for row in (table.get("data", {}).get("grid") or [])]


def build_table_doc(post: dict, skip: set[str] = frozenset()) -> dict:
    pages = {int(k): [v["size"]["width"], v["size"]["height"]] for k, v in post["pages"].items()}
    texts = {t["self_ref"]: t.get("text", "") for t in post.get("texts", [])}
    tables = {}
    for t in post.get("tables", []):
        provs = t.get("prov") or []
        rows = _rows(t)
        tables[t["self_ref"]] = {
            "provs": [{"page": p["page_no"], "bbox": to_topleft(p["bbox"], pages[p["page_no"]][1])} for p in provs],
            "rows": t.get("data", {}).get("num_rows", 0),
            "cols": t.get("data", {}).get("num_cols", 0),
            "caption": " ".join(texts.get(c["$ref"], "") for c in t.get("captions", []))[:300],
            "first": rows[:ROWS_SHOWN],
            "last": rows[-ROWS_SHOWN:] if len(rows) > ROWS_SHOWN else [],
        }
    order = reading_order(post)
    pos = {it["self_ref"]: i for i, it in enumerate(order)}
    pairs = []
    for p in candidate_pairs(post, skip):
        between = order[pos[p["a"]] + 1 : pos[p["b"]]]
        pairs.append({**p, "between": [{"label": it["label"], "text": it.get("text", "")[:200]} for it in between]})
    return {"version": TABLES_CACHE_VERSION, "pages": pages, "tables": tables, "pairs": pairs}


def build_tables_cache(data_dir: Path, cache_dir: Path, stems: list[str], log=print) -> None:
    out_dir = cache_dir / "tables"
    out_dir.mkdir(parents=True, exist_ok=True)
    nd_file = data_dir / "03_manual_refined" / NOT_DATA_FILE
    not_data = load_not_data(nd_file)
    nd_mtime = nd_file.stat().st_mtime if nd_file.exists() else 0
    for i, stem in enumerate(stems, 1):
        out = out_dir / f"{stem}.json"
        src = data_dir / "02_post_processed" / f"{stem}.json"
        if out.exists() and out.stat().st_mtime >= max(src.stat().st_mtime, nd_mtime):
            try:
                if json.loads(out.read_text()).get("version") == TABLES_CACHE_VERSION:
                    continue
            except json.JSONDecodeError:
                pass
        log(f"[tables cache] {i}/{len(stems)} {stem}")
        post = json.loads(src.read_text())
        doc = build_table_doc(post, not_data.get(nfc(stem), set()))
        del post
        gc.collect()
        tmp = out.with_suffix(".tmp")
        tmp.write_text(json.dumps(doc))
        os.replace(tmp, out)


def nfc(s: str) -> str:
    return unicodedata.normalize("NFC", s)


class TableReview:
    """Candidate pairs of every doc, with the saved decisions. Call under the server's lock."""

    def __init__(self, data_dir: Path, cache_dir: Path, stems: list[str], splits_path: Path, log=print):
        build_tables_cache(data_dir, cache_dir, stems, log=log)
        self.dir = data_dir / "03_manual_refined" / "tables"
        self.docs = {s: json.loads((cache_dir / "tables" / f"{s}.json").read_text()) for s in stems}
        self.split = {}
        if splits_path.exists():
            sp = json.loads(splits_path.read_text())
            for name in ("dev", "test"):
                for d in sp.get(name, []):
                    self.split[nfc(d)] = name
        self.saved = {s: self._read(s) for s in stems}

    def _path(self, doc: str) -> Path:
        return self.dir / f"{doc}.json"

    def _read(self, doc: str) -> dict[tuple[str, str], dict]:
        f = self._path(doc)
        if not f.exists():
            return {}
        return {(p["a"], p["b"]): p for p in json.loads(f.read_text())["pairs"]}

    def _write(self, doc: str) -> None:
        saved = self.saved[doc]
        rows = []
        for p in self.docs[doc]["pairs"]:  # candidate order; keep any extra keys already in the file
            key = (p["a"], p["b"])
            base = {k: p[k] for k in ("a", "b", "page_a", "page_b")}
            rows.append({**base, "merge": None, **saved.get(key, {})})
        self.dir.mkdir(parents=True, exist_ok=True)
        tmp = self._path(doc).with_suffix(".tmp")
        tmp.write_text(json.dumps({"doc": doc, "base": "02_post_processed", "pairs": rows}, indent=1, ensure_ascii=False) + "\n")
        os.replace(tmp, self._path(doc))

    def pairs(self) -> list[dict]:
        out = []
        for doc, d in self.docs.items():
            saved = self.saved[doc]
            for i, p in enumerate(d["pairs"]):
                s = saved.get((p["a"], p["b"]), {})
                out.append({
                    "doc": doc,
                    "i": i,
                    "a": p["a"],
                    "b": p["b"],
                    "page_a": p["page_a"],
                    "page_b": p["page_b"],
                    "split": self.split.get(nfc(doc), ""),
                    "merge": s.get("merge"),
                    "source": s.get("source"),
                    "flag": s.get("flag"),
                    "toc": bool(s.get("toc")),
                    "hold": bool(s.get("hold")),
                    "note": s.get("note", ""),
                    "suggestion": s.get("suggestion"),
                })
        return out

    def detail(self, doc: str, i: int) -> dict:
        d = self.docs[doc]
        p = d["pairs"][i]
        s = self.saved[doc].get((p["a"], p["b"]), {})
        return {
            **p,
            "doc": doc,
            "i": i,
            "pages": {str(k): v for k, v in d["pages"].items() if k in (p["page_a"], p["page_b"])},
            "A": d["tables"][p["a"]],
            "B": d["tables"][p["b"]],
            "others": {  # other tables on the two pages, drawn dashed
                ref: t["provs"] for ref, t in d["tables"].items()
                if ref not in (p["a"], p["b"]) and any(pr["page"] in (p["page_a"], p["page_b"]) for pr in t["provs"])
            },
            "merge": s.get("merge"),
            "source": s.get("source"),
            "flag": s.get("flag"),
            "toc": bool(s.get("toc")),
            "hold": bool(s.get("hold")),
            "auto_why": s.get("auto_why"),
            "rule": s.get("rule"),
            "note": s.get("note", ""),
            "suggestion": s.get("suggestion"),
        }

    def snapshot(self, doc: str, i: int) -> dict:
        p = self.docs[doc]["pairs"][i]
        return dict(self.saved[doc].get((p["a"], p["b"]), {}))

    def restore(self, doc: str, i: int, snap: dict) -> None:
        p = self.docs[doc]["pairs"][i]
        key = (p["a"], p["b"])
        if snap:
            self.saved[doc][key] = snap
        else:
            self.saved[doc].pop(key, None)
        self._write(doc)

    def update(self, doc: str, i: int, fields: dict) -> dict:
        """fields: {"merge": bool | None} and/or {"note": str}."""
        unknown = set(fields) - {"merge", "note"}
        if unknown:
            raise ValueError(f"unknown fields: {sorted(unknown)}")
        if "merge" in fields and fields["merge"] not in (True, False, None):
            raise ValueError("merge must be true, false or null")
        p = self.docs[doc]["pairs"][i]
        key = (p["a"], p["b"])
        row = {**{k: p[k] for k in ("a", "b", "page_a", "page_b")}, "merge": None, **self.saved[doc].get(key, {})}
        if "merge" in fields:
            row["merge"] = fields["merge"]
            row["source"] = "manual"
        if "note" in fields:
            if fields["note"]:
                row["note"] = fields["note"]
            else:
                row.pop("note", None)
        row["updated"] = datetime.now().isoformat(timespec="seconds")
        self.saved[doc][key] = row
        self._write(doc)
        return row

    def progress(self) -> dict:
        n = done = 0
        for doc, d in self.docs.items():
            for p in d["pairs"]:
                n += 1
                done += isinstance(self.saved[doc].get((p["a"], p["b"]), {}).get("merge"), bool)
        return {"pairs": n, "decided": done}
