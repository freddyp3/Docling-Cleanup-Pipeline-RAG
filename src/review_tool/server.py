"""Local HTTP server for the review tool (standard library only)."""

from __future__ import annotations

import json
import mimetypes
import threading
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote, urlparse

from . import CAPTION_VERDICTS, NOT_FURNITURE
from .cache import build_cache, doc_stems, load_cached_doc
from .grouping import group_pictures
from .store import AnnotationStore, validate

STATIC_DIR = Path(__file__).parent / "static"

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
    return ", ".join(parts) or "edit"


class ReviewState:
    def __init__(self, data_dir: Path, max_distance: int, log=print):
        self.data_dir = data_dir
        self.cache_dir = data_dir / ".review_cache"
        self.out_dir = data_dir / "03_manual_refined"
        build_cache(data_dir, self.cache_dir, log=log)
        self.store = AnnotationStore(self.out_dir / "annotations")
        self.lock = threading.Lock()
        self.undo_stack: list[dict] = []  # this session only; newest last

        self.docs = {stem: load_cached_doc(self.cache_dir, stem) for stem in doc_stems(data_dir)}
        items = []
        for stem, d in self.docs.items():
            for p in d["pictures"]:
                items.append(((stem, p["idx"]), int(p["hash"], 16), p["img_w"] / max(p["img_h"], 1)))
        log(f"[groups] grouping {len(items)} pictures")
        self.base_groups = {f"g{i}": g for i, g in enumerate(group_pictures(items, max_distance=max_distance))}
        log(f"[groups] {len(self.base_groups)} groups")

    # --- helpers -------------------------------------------------------------

    def pic(self, doc: str, idx: int) -> dict:
        return self.docs[doc]["pictures"][idx]

    def entry(self, doc: str, idx: int) -> dict:
        return self.store.get(doc, self.pic(doc, idx)["ref"])

    def current_captions(self, doc: str, idx: int) -> list[str]:
        e = self.entry(doc, idx)
        return e["captions"] if e.get("fixed") else self.pic(doc, idx)["captions02"]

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
        self.store.restore(step["snapshot"])
        docs = sorted({doc for doc, _, _ in step["snapshot"]})
        return {"label": step["label"], "focus": step["focus"], "docs": docs, "remaining": len(self.undo_stack)}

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
                        "has_caption": bool(self.current_captions(doc, p["idx"])),
                        "verdict": e.get("caption_verdict"),
                        "fixed": bool(e.get("fixed")),
                        "added_by_02": bool(p["captions02"]) and not p["captions01"],
                    }
                )
        return out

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
                    "pictures": n,
                    "furniture_decided": furn,
                    "figures": len(figs),
                    "captions_checked": sum(1 for e in figs if e.get("caption_verdict")),
                    "to_fix": sum(
                        1 for e in figs if e.get("caption_verdict") in ("incorrect", "missing") and not e.get("fixed")
                    ),
                }
            )
        return {"docs": docs, "verdicts": CAPTION_VERDICTS}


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
                if parts[:2] == ["api", "doc"] and len(parts) == 3:
                    doc = self._doc(parts[2])
                    return self._json({**state.docs[doc], "annotations": state.store.doc(doc)})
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
                    if parts == ["api", "undo"]:
                        return self._json({"ok": True, "undone": state.undo()})
            except (KeyError, ValueError, IndexError, json.JSONDecodeError) as e:
                return self._json({"error": str(e)}, HTTPStatus.BAD_REQUEST)
            return self._json({"error": "not found"}, HTTPStatus.NOT_FOUND)

    return Handler


def serve(data_dir: Path, host: str, port: int, max_distance: int) -> None:
    state = ReviewState(data_dir, max_distance)
    server = ThreadingHTTPServer((host, port), make_handler(state))
    print(f"[review] open http://{host}:{port}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
