"""Local HTTP server for the review tool (standard library only)."""

from __future__ import annotations

import json
import mimetypes
import threading
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote, urlparse

from . import CAPTION_VERDICTS, FURNITURE_CATEGORIES, NOT_FURNITURE
from .cache import build_cache, doc_stems, load_cached_doc
from .grouping import DEFAULT_MAX_SHIFT, group_pictures
from .store import AnnotationStore, validate
from .tables import TableReview

STATIC_DIR = Path(__file__).parent / "static"


def page_centre(doc: dict, pic: dict) -> tuple[float, float]:
    """The picture's centre as fractions of its page (origin top-left), for grouping by position."""
    w, h = doc["pages"][str(pic["page"])]
    x0, y0, x1, y1 = pic["bbox"]
    return (x0 + x1) / 2 / w, (y0 + y1) / 2 / h

LABELS = {
    "logo": "logo",
    "header_footer": "header/footer",
    "decorative": "decorative",
    "other": "other",
    NOT_FURNITURE: "not furniture",
}


def describe(fields: dict) -> str:
    """Readable label for an edit, shown after an undo."""
    parts = []
    if fields.get("furniture"):
        parts.append(LABELS[fields["furniture"]])
    if fields.get("caption_verdict"):
        parts.append(f"caption {fields['caption_verdict']}")
    if fields.get("fixed"):
        parts.append("caption fix")
    if "note" in fields:
        parts.append("note")
    if fields.get("label_checked"):
        parts.append("label checked")
    return ", ".join(parts) or "edit"


class ReviewState:
    def __init__(
        self,
        data_dir: Path,
        max_distance: int,
        log=print,
        splits: Path | None = None,
        max_shift: float = DEFAULT_MAX_SHIFT,
        tables_only: bool = False,
    ):
        self.data_dir = data_dir
        self.tables_only = tables_only  # the UI shows only the Data tables tab
        self.cache_dir = data_dir / ".review_cache"
        self.out_dir = data_dir / "03_manual_refined"
        # dev/test split, for the Cover pages tab (dev only). Default: splits.json next to the data folder.
        self.splits_path = splits if splits is not None else data_dir.parent / "splits.json"
        self.keywords_path = self.out_dir / "logo_keywords.json"
        build_cache(data_dir, self.cache_dir, log=log)
        self.store = AnnotationStore(self.out_dir / "annotations")
        self.lock = threading.Lock()
        self.undo_stack: list[dict] = []  # this session only; newest last

        self.docs = {stem: load_cached_doc(self.cache_dir, stem) for stem in doc_stems(data_dir)}
        items = []
        for stem, d in self.docs.items():
            for p in d["pictures"]:
                items.append(((stem, p["idx"]), int(p["hash"], 16), p["img_w"] / max(p["img_h"], 1), page_centre(d, p)))
        log(f"[groups] grouping {len(items)} pictures")
        groups = group_pictures(items, max_distance=max_distance, max_shift=max_shift)
        self.base_groups = {f"g{i}": g for i, g in enumerate(groups)}
        log(f"[groups] {len(self.base_groups)} groups")
        self.group_of = {m: gid for gid, members in self.base_groups.items() for m in members}
        self.ref_idx = {stem: {p["ref"]: p["idx"] for p in d["pictures"]} for stem, d in self.docs.items()}
        # doc -> {page: [picture idx, ...]}, only pages that have pictures
        self.page_pics: dict[str, dict[int, list[int]]] = {}
        for stem, d in self.docs.items():
            pages = self.page_pics.setdefault(stem, {})
            for p in d["pictures"]:
                pages.setdefault(p["page"], []).append(p["idx"])
        self.tables = TableReview(data_dir, self.cache_dir, list(self.docs), self.splits_path, log=log)

    # --- helpers -------------------------------------------------------------

    def pic(self, doc: str, idx: int) -> dict:
        return self.docs[doc]["pictures"][idx]

    def entry(self, doc: str, idx: int) -> dict:
        return self.store.get(doc, self.pic(doc, idx)["ref"])

    def current_captions(self, doc: str, idx: int) -> list[str]:
        e = self.entry(doc, idx)
        return e["captions"] if e.get("fixed") else self.pic(doc, idx)["captions02"]

    def has_caption(self, doc: str, idx: int) -> bool:
        """A linked Docling caption or a typed one."""
        e = self.entry(doc, idx)
        return bool(self.current_captions(doc, idx)) or bool(e.get("fixed") and e.get("caption_text"))

    # --- groups --------------------------------------------------------------

    def groups(self) -> list[dict]:
        out = []
        for gid, members in self.base_groups.items():
            kept = [m for m in members if not self.entry(*m).get("ungrouped")]
            if kept:
                out.append(self._group_summary(gid, kept))
            for m in members:
                if m not in kept:
                    out.append(self._group_summary(f"u:{m[0]}:{m[1]}", [m]))
        out.sort(key=lambda g: -g["size"])
        return out

    def group_members(self, gid: str) -> list[tuple[str, int]]:
        if gid.startswith("u:"):
            doc, idx = gid.removeprefix("u:").rsplit(":", 1)
            return [(doc, int(idx))]
        return [m for m in self.base_groups[gid] if not self.entry(*m).get("ungrouped")]

    ODD_AREA_RATIO = 4.0  # 4x bigger or smaller (share of its page) than typical = odd

    def _split_odd(self, members: list[tuple[str, int]]) -> tuple[list[tuple[str, int]], list[tuple[str, int]]]:
        """Members that probably don't belong: a different 02 layer than most of the group, or a very
        different size on the page than the typical member. The hash alone
        can't tell a tiny logo from a full-page chart with the same rough light/dark pattern."""
        if len(members) < 2:
            return [], members
        layers = [self.pic(*m)["layer02"] for m in members]
        counts = {layer: layers.count(layer) for layer in set(layers)}
        top = max(counts.values())
        majority = {layer for layer, c in counts.items() if c == top}
        majority = majority if len(majority) == 1 else {layers[0]}  # tie: side with the leader
        areas = sorted(self.pic(*m)["area_frac"] for m in members)
        # Size reference: the median member (robust to a few outliers); with 2 members, the leader.
        ref = max(areas[len(areas) // 2] if len(members) > 2 else self.pic(*members[0])["area_frac"], 1e-9)
        odd, rest = [], []
        for m, layer in zip(members, layers):
            ratio = max(self.pic(*m)["area_frac"], 1e-9) / ref
            is_odd = layer not in majority or not (1 / self.ODD_AREA_RATIO <= ratio <= self.ODD_AREA_RATIO)
            (odd if is_odd else rest).append(m)
        return odd, rest

    def _group_summary(self, gid: str, members: list[tuple[str, int]]) -> dict:
        odd, rest = self._split_odd(members)
        members = odd + rest  # odd members first, so they are never hidden behind "Show all"
        values = [self.entry(*m).get("furniture") for m in members]
        decided = [v for v in values if v]
        if not decided:
            decision = None
        elif len(decided) < len(values):
            decision = "partial"
        elif len(set(decided)) > 1:
            decision = "mixed"
        else:
            decision = decided[0]
        layers = [self.pic(*m)["layer02"] for m in members]
        return {
            "id": gid,
            "size": len(members),
            "n_docs": len({m[0] for m in members}),
            "members": members,
            "n_odd": len(odd),
            "rep": (rest or odd)[0],
            "furniture02": layers.count("furniture"),
            "decision": decision,
        }

    def decide_group(self, gid: str, furniture: str) -> None:
        members = self.group_members(gid)
        keys = [(doc, self.pic(doc, idx)["ref"]) for doc, idx in members]
        self._record(keys, f"{LABELS[furniture]} ({len(keys)} picture{'s' if len(keys) > 1 else ''})", members[0])
        self.store.update_many(keys, {"furniture": furniture, "furniture_source": "group"})

    # --- edits on one picture --------------------------------------------------

    def update_picture(self, doc: str, idx: int, fields: dict) -> dict:
        ref = self.pic(doc, idx)["ref"]
        validate({k: v for k, v in fields.items() if v is not None})
        self._record([(doc, ref)], describe(fields), (doc, idx))
        return self.store.update(doc, ref, fields)

    def ungroup(self, doc: str, idx: int) -> dict:
        ref = self.pic(doc, idx)["ref"]
        self._record([(doc, ref)], "wrong group", (doc, idx))
        return self.store.update(doc, ref, {"ungrouped": True, "furniture": None, "furniture_source": None})

    # --- by document ---------------------------------------------------------
    # 02 is the starting point: a picture with no saved decision is shown with 02's layer and
    # captions. It only counts as decided once the reviewer (or "accept 02") has saved it.

    def is_decided(self, doc: str, idx: int) -> bool:
        """Furniture pictures need a category; real figures also need a caption verdict."""
        e = self.entry(doc, idx)
        furn = e.get("furniture")
        return bool(furn) and (furn != NOT_FURNITURE or bool(e.get("caption_verdict")))

    def group_info(self, doc: str, idx: int) -> dict | None:
        """The cross-document group a picture is in, or None if it is alone or was pulled out.
        `decision` is the furniture value its decided members agree on (None if none or mixed)."""
        if self.entry(doc, idx).get("ungrouped"):
            return None
        gid = self.group_of[(doc, idx)]
        members = self.group_members(gid)
        if len(members) < 2:
            return None
        decided = {v for m in members if (v := self.entry(*m).get("furniture"))}
        return {"id": gid, "others": len(members) - 1, "decision": decided.pop() if len(decided) == 1 else None}

    def accept_fields(self, doc: str, idx: int) -> dict | None:
        """What "accept 02" saves for one picture: only the parts of its decision that are missing.

        None = nothing to save. That includes a picture 02 marked furniture whose category is not
        known: 02 records no category, so it is taken from the picture's group when the group has
        one, and otherwise left for the reviewer.
        """
        p, e = self.pic(doc, idx), self.entry(doc, idx)
        fields: dict = {}
        furn = e.get("furniture")
        if not furn:
            if p["layer02"] == "furniture":
                group = self.group_info(doc, idx)
                if not group or group["decision"] not in FURNITURE_CATEGORIES:
                    return None
                furn = group["decision"]
                fields.update(furniture=furn, furniture_source="group")
            else:
                furn = NOT_FURNITURE
                fields.update(furniture=furn, furniture_source="single")
        if furn == NOT_FURNITURE and not e.get("caption_verdict"):
            fields["caption_verdict"] = "correct" if self.current_captions(doc, idx) else "intended"
        return fields or None

    def accept_page(self, doc: str, page: int) -> dict:
        """Accepts 02 for every picture on the page that is not decided yet, as one undo step."""
        updates = []
        for idx in self.page_pics[doc].get(page, []):
            fields = self.accept_fields(doc, idx)
            if fields:
                updates.append((idx, self.pic(doc, idx)["ref"], fields))
        entries = {}
        if updates:
            n = len(updates)
            label = f"accept 02 on p. {page} ({n} picture{'s' if n > 1 else ''})"
            self._record([(doc, ref) for _, ref, _ in updates], label, (doc, updates[0][0]))
            saved = self.store.update_each([(doc, ref, fields) for _, ref, fields in updates])
            entries = {ref: entry for (_, ref, _), entry in zip(updates, saved)}
        skipped = sum(1 for idx in self.page_pics[doc].get(page, []) if not self.is_decided(doc, idx))
        return {"count": len(updates), "skipped": skipped, "entries": entries}

    def doc_progress(self, doc: str) -> dict:
        pages = self.page_pics[doc]
        checked = sum(1 for idxs in pages.values() if all(self.is_decided(doc, i) for i in idxs))
        return {"pic_pages": len(pages), "pages_checked": checked}

    def next_undecided(self, doc: str, page: int) -> int | None:
        """The first later page that has a picture without a decision (None if there is none)."""
        for pg in sorted(self.page_pics[doc]):
            if pg > page and not all(self.is_decided(doc, i) for i in self.page_pics[doc][pg]):
                return pg
        return None

    def page(self, doc: str, page: int) -> dict:
        """Everything the by-document tab shows for one page."""
        d = self.docs[doc]
        if str(page) not in {str(k) for k in d["pages"]}:
            raise KeyError(page)
        pictures = []
        for idx in self.page_pics[doc].get(page, []):
            p, e = self.pic(doc, idx), self.entry(doc, idx)
            furn = e.get("furniture")
            captions = self.current_captions(doc, idx)
            pictures.append(
                {
                    **{k: p[k] for k in ("idx", "ref", "page", "bbox", "img_w", "img_h", "area_frac", "layer02", "captions02")},
                    "doc": doc,
                    "entry": e,
                    # layer and captions as they stand now: the saved decision, or 02's answer
                    "layer": ("body" if furn == NOT_FURNITURE else "furniture") if furn else p["layer02"],
                    "captions": captions,
                    "has_caption": self.has_caption(doc, idx),
                    "decided": self.is_decided(doc, idx),
                    "group": self.group_info(doc, idx),
                    "accept": self.accept_fields(doc, idx),
                }
            )
        text_by_ref = {t["ref"]: t for t in d["texts"]}
        pic_idx = {p["ref"]: p["idx"] for p in d["pictures"]}
        items = []
        for o in d.get("order", []):
            if o["page"] != page:
                continue
            item = {k: o[k] for k in ("ref", "label", "layer", "depth")}
            item["text"] = o.get("text") or text_by_ref.get(o["ref"], {}).get("text", "")
            if o["ref"] in pic_idx:
                item["idx"] = pic_idx[o["ref"]]
            items.append(item)
        return {
            "doc": doc,
            "page": page,
            "n_pages": len(d["pages"]),
            "pictures": pictures,
            "texts": [t for t in d["texts"] if t["page"] == page],
            "items": items,
            "checked": all(p["decided"] for p in pictures),
            "next_undecided": self.next_undecided(doc, page),
            "progress": self.doc_progress(doc),
        }

    # --- undo ------------------------------------------------------------------

    UNDO_LIMIT = 1000

    def _record(self, keys: list[tuple[str, str]], label: str, focus: tuple[str, int]) -> None:
        self.undo_stack.append({"snapshot": self.store.snapshot(keys), "label": label, "focus": list(focus)})
        del self.undo_stack[: -self.UNDO_LIMIT]

    def undo(self) -> dict | None:
        """Reverts the most recent change. Returns what was undone, or None if nothing is left."""
        if not self.undo_stack:
            return None
        step = self.undo_stack.pop()
        if step.get("kind") == "table":
            doc, i = step["focus"]
            self.tables.restore(doc, i, step["snapshot"])
            return {"label": step["label"], "focus": step["focus"], "docs": [], "refs": [], "kind": "table",
                    "remaining": len(self.undo_stack)}
        self.store.restore(step["snapshot"])
        docs = sorted({doc for doc, _, _ in step["snapshot"]})
        refs = [[doc, ref] for doc, ref, _ in step["snapshot"]]
        return {"label": step["label"], "focus": step["focus"], "docs": docs, "refs": refs, "remaining": len(self.undo_stack)}

    def update_table_pair(self, doc: str, i: int, fields: dict) -> dict:
        snap = self.tables.snapshot(doc, i)
        row = self.tables.update(doc, i, fields)
        label = {True: "merge", False: "separate", None: "decision cleared"}[fields["merge"]] if "merge" in fields else "note"
        self.undo_stack.append({"kind": "table", "snapshot": snap, "label": f"table pair: {label}", "focus": [doc, i]})
        del self.undo_stack[: -self.UNDO_LIMIT]
        return row

    # --- queues --------------------------------------------------------------

    def figure_queue(self) -> list[dict]:
        out = []
        for doc, d in self.docs.items():
            for p in d["pictures"]:
                e = self.store.get(doc, p["ref"])
                if e.get("furniture") != NOT_FURNITURE:
                    continue
                out.append(
                    {
                        "doc": doc,
                        "idx": p["idx"],
                        "page": p["page"],
                        "has_caption": self.has_caption(doc, p["idx"]),
                        "verdict": e.get("caption_verdict"),
                        "fixed": bool(e.get("fixed")),
                        "added_by_02": bool(p["captions02"]) and not p["captions01"],
                    }
                )
        return out

    # --- checklists --------------------------------------------------------------
    # Pictures to double-check, one JSON file per list in 03_manual_refined/checks/:
    #   {"title": "...", "description": "...", "items": [{"doc": "<stem>", "ref": "#/pictures/3", "why": "..."}]}
    # Made by scripts/make_checklists.py. Checking a picture saves label_checked on its annotation,
    # so a picture that is in two lists is checked in both.

    def checklists(self) -> list[dict]:
        out = []
        for f in sorted((self.out_dir / "checks").glob("*.json")):
            data = json.loads(f.read_text())
            items, missing = [], 0
            for it in data["items"]:
                idx = self.ref_idx.get(it["doc"], {}).get(it["ref"])
                if idx is None:
                    missing += 1
                    continue
                e = self.entry(it["doc"], idx)
                items.append(
                    {
                        **it,
                        "idx": idx,
                        "page": self.pic(it["doc"], idx)["page"],
                        "furniture": e.get("furniture"),
                        "checked": bool(e.get("label_checked")),
                    }
                )
            out.append(
                {
                    "id": f.stem,
                    "title": data.get("title", f.stem),
                    "description": data.get("description", ""),
                    "items": items,
                    "missing": missing,  # items whose doc or picture isn't in the data
                }
            )
        return out

    # --- cover pages ------------------------------------------------------------
    # The first pages of each dev document, for building the logo keyword list (v1 plan, T1.0).
    # Keywords and reviewed pages are saved in 03_manual_refined/logo_keywords.json:
    #   {"keywords": ["Prepared for", ...], "reviewed": {"<doc>": [1, 2]}}

    COVER_PAGES = 5  # the tab's page filter goes up to this

    def cover_docs(self) -> tuple[str, list[str]]:
        """("dev", the dev docs) from the splits file, or ("all", every doc) if there is no splits file."""
        if self.splits_path.exists():
            dev = set(json.loads(self.splits_path.read_text())["dev"])
            return "dev", [doc for doc in self.docs if doc in dev]
        return "all", list(self.docs)

    def _keywords_file(self) -> dict:
        data = json.loads(self.keywords_path.read_text()) if self.keywords_path.exists() else {}
        return {"keywords": data.get("keywords", []), "reviewed": data.get("reviewed", {})}

    def covers(self) -> dict:
        split, docs = self.cover_docs()
        kw = self._keywords_file()
        pages = []
        for doc in docs:
            n_pages = len(self.docs[doc]["pages"])
            for page in range(1, min(n_pages, self.COVER_PAGES) + 1):
                idxs = self.page_pics[doc].get(page, [])
                logos = [i for i in idxs if self.entry(doc, i).get("furniture") == "logo"]
                reviewed = page in kw["reviewed"].get(doc, [])
                pages.append({"doc": doc, "page": page, "n_pages": n_pages, "logos": logos, "reviewed": reviewed})
        return {"split": split, "max_pages": self.COVER_PAGES, "keywords": kw["keywords"], "pages": pages}

    def update_covers(self, body: dict) -> dict:
        """{"keywords": [...]} replaces the keyword list; {"doc", "page", "reviewed": bool} marks one page."""
        if not isinstance(body, dict):
            raise ValueError("expected a JSON object")
        kw = self._keywords_file()
        if "keywords" in body:
            words = body["keywords"]
            if not isinstance(words, list) or not all(isinstance(w, str) for w in words):
                raise ValueError("keywords must be a list of strings")
            seen, clean = set(), []
            for w in (w.strip() for w in words):
                if w and w.lower() not in seen:  # one copy of each keyword, ignoring case
                    seen.add(w.lower())
                    clean.append(w)
            kw["keywords"] = clean
        if "doc" in body:
            doc, page, reviewed = body["doc"], body.get("page"), body.get("reviewed")
            if doc not in self.docs:
                raise KeyError(doc)
            if isinstance(page, bool) or not isinstance(page, int) or not 1 <= page <= len(self.docs[doc]["pages"]):
                raise ValueError(f"bad page: {page!r}")
            if not isinstance(reviewed, bool):
                raise ValueError("reviewed must be true or false")
            pages = set(kw["reviewed"].get(doc, []))
            if reviewed:
                pages.add(page)
            else:
                pages.discard(page)
            if pages:
                kw["reviewed"][doc] = sorted(pages)
            else:
                kw["reviewed"].pop(doc, None)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        tmp = self.keywords_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(kw, indent=1, ensure_ascii=False))
        tmp.replace(self.keywords_path)
        return self.covers()

    def summary(self) -> dict:
        docs = []
        for doc, d in self.docs.items():
            ann = self.store.doc(doc)
            n = len(d["pictures"])
            furn = sum(1 for e in ann.values() if e.get("furniture"))
            figs = [e for e in ann.values() if e.get("furniture") == NOT_FURNITURE]
            docs.append(
                {
                    "doc": doc,
                    "pages": len(d["pages"]),
                    **self.doc_progress(doc),
                    "pictures": n,
                    "furniture_decided": furn,
                    "figures": len(figs),
                    "captions_checked": sum(1 for e in figs if e.get("caption_verdict")),
                    "to_fix": sum(
                        1 for e in figs if e.get("caption_verdict") in ("incorrect", "missing") and not e.get("fixed")
                    ),
                }
            )
        return {"docs": docs, "verdicts": CAPTION_VERDICTS, "tables": self.tables.progress(), "tables_only": self.tables_only}


def make_handler(state: ReviewState):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):  # keep the terminal quiet
            pass

        # --- responses -------------------------------------------------------

        def _json(self, obj, status=HTTPStatus.OK):
            body = json.dumps(obj).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _file(self, path: Path, ctype: str | None = None, cache: bool = False):
            if not path.is_file():
                return self._json({"error": "not found"}, HTTPStatus.NOT_FOUND)
            data = path.read_bytes()
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", ctype or mimetypes.guess_type(path.name)[0] or "application/octet-stream")
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "max-age=86400" if cache else "no-cache")
            self.end_headers()
            self.wfile.write(data)

        def _doc(self, name: str) -> str:
            doc = unquote(name)
            if doc not in state.docs:
                raise KeyError(doc)
            return doc

        # --- routes ----------------------------------------------------------

        def do_GET(self):
            parts = [p for p in urlparse(self.path).path.split("/") if p]
            try:
                if not parts:
                    return self._file(STATIC_DIR / "index.html")
                if parts[0] == "static" and len(parts) == 2 and "/" not in unquote(parts[1]):
                    return self._file(STATIC_DIR / unquote(parts[1]))
                if parts[0] == "pdf" and len(parts) == 2:
                    doc = self._doc(parts[1])
                    return self._file(state.data_dir / "00_source_pdfs" / f"{doc}.pdf", "application/pdf", cache=True)
                if parts[0] == "thumb" and len(parts) == 3:
                    doc = self._doc(parts[1])
                    idx = int(parts[2].removesuffix(".png"))
                    return self._file(state.cache_dir / "thumbs" / doc / f"{idx}.png", "image/png", cache=True)
                if parts[:2] == ["api", "summary"]:
                    return self._json(state.summary())
                if parts[:2] == ["api", "groups"]:
                    with state.lock:
                        return self._json(state.groups())
                if parts[:2] == ["api", "figures"]:
                    with state.lock:
                        return self._json(state.figure_queue())
                if parts[:2] == ["api", "checks"]:
                    with state.lock:
                        return self._json(state.checklists())
                if parts[:2] == ["api", "covers"]:
                    with state.lock:
                        return self._json(state.covers())
                if parts[:2] == ["api", "tables"]:
                    with state.lock:
                        return self._json(state.tables.pairs())
                if parts[:2] == ["api", "table"] and len(parts) == 4:
                    doc = self._doc(parts[2])
                    with state.lock:
                        return self._json(state.tables.detail(doc, int(parts[3])))
                if parts[:2] == ["api", "doc"] and len(parts) == 3:
                    doc = self._doc(parts[2])
                    slim = {k: v for k, v in state.docs[doc].items() if k != "order"}
                    return self._json({**slim, "annotations": state.store.doc(doc)})
                if parts[:2] == ["api", "page"] and len(parts) == 4:
                    doc = self._doc(parts[2])
                    with state.lock:
                        return self._json(state.page(doc, int(parts[3])))
            except (KeyError, ValueError):
                return self._json({"error": "not found"}, HTTPStatus.NOT_FOUND)
            return self._json({"error": "not found"}, HTTPStatus.NOT_FOUND)

        def do_POST(self):
            parts = [p for p in urlparse(self.path).path.split("/") if p]
            try:
                body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
                with state.lock:
                    if parts == ["api", "group_decide"]:
                        state.decide_group(body["group"], body["furniture"])
                        return self._json({"ok": True})
                    if parts == ["api", "picture"]:
                        doc = body["doc"]
                        if doc not in state.docs:
                            raise KeyError(doc)
                        entry = state.update_picture(doc, int(body["idx"]), body["fields"])
                        return self._json({"ok": True, "entry": entry})
                    if parts == ["api", "ungroup"]:
                        doc = body["doc"]
                        if doc not in state.docs:
                            raise KeyError(doc)
                        entry = state.ungroup(doc, int(body["idx"]))
                        return self._json({"ok": True, "entry": entry})
                    if parts == ["api", "accept_page"]:
                        doc = body["doc"]
                        if doc not in state.docs:
                            raise KeyError(doc)
                        return self._json({"ok": True, **state.accept_page(doc, int(body["page"]))})
                    if parts == ["api", "table"]:
                        doc = body["doc"]
                        if doc not in state.docs:
                            raise KeyError(doc)
                        return self._json({"ok": True, "pair": state.update_table_pair(doc, int(body["i"]), body["fields"])})
                    if parts == ["api", "undo"]:
                        return self._json({"ok": True, "undone": state.undo()})
                    if parts == ["api", "covers"]:
                        return self._json(state.update_covers(body))
            except (KeyError, ValueError, IndexError, json.JSONDecodeError) as e:
                return self._json({"error": str(e)}, HTTPStatus.BAD_REQUEST)
            return self._json({"error": "not found"}, HTTPStatus.NOT_FOUND)

    return Handler


def serve(
    data_dir: Path, host: str, port: int, max_distance: int, max_shift: float = DEFAULT_MAX_SHIFT, tables_only: bool = False
) -> None:
    state = ReviewState(data_dir, max_distance, max_shift=max_shift, tables_only=tables_only)
    server = ThreadingHTTPServer((host, port), make_handler(state))
    print(f"[review] open http://{host}:{port}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
