"""Black-box spec tests for caption correction v1 (python -m src.captioning rules).

Written from the method's spec and src/captioning/README.md only, not from the code.
Each test builds small hand-made DoclingDocument JSON files in a tmp dir and runs the CLI on them.
"""

from __future__ import annotations

import copy
import json
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
PAGE_W, PAGE_H = 612.0, 792.0


# ---------- fixture builder ----------


class Doc:
    """Minimal DoclingDocument builder. Boxes are (l, t, r, b) in BOTTOMLEFT coordinates."""

    def __init__(self, name: str, pages: int = 1):
        self.name = name
        self.d = {
            "schema_name": "DoclingDocument",
            "version": "1.10.0",
            "name": name,
            "origin": {"mimetype": "application/pdf", "binary_hash": 1, "filename": name + ".pdf"},
            "furniture": {"self_ref": "#/furniture", "children": [], "content_layer": "furniture",
                          "name": "_root_", "label": "unspecified"},
            "body": {"self_ref": "#/body", "children": [], "content_layer": "body",
                     "name": "_root_", "label": "unspecified"},
            "groups": [],
            "texts": [],
            "pictures": [],
            "tables": [],
            "key_value_items": [],
            "form_items": [],
            "pages": {str(i): {"size": {"width": PAGE_W, "height": PAGE_H}, "page_no": i}
                      for i in range(1, pages + 1)},
        }

    @staticmethod
    def _prov(page, box, n=0):
        l, t, r, b = box
        return [{"page_no": page, "bbox": {"l": l, "t": t, "r": r, "b": b, "coord_origin": "BOTTOMLEFT"},
                 "charspan": [0, n]}]

    def _node(self, ref: str) -> dict:
        if ref == "#/body":
            return self.d["body"]
        _, kind, i = ref.split("/")
        return self.d[kind][int(i)]

    def group(self, parent="#/body") -> str:
        ref = f"#/groups/{len(self.d['groups'])}"
        self.d["groups"].append({"self_ref": ref, "parent": {"$ref": parent}, "children": [],
                                 "content_layer": "body", "name": "list", "label": "list"})
        self._node(parent)["children"].append({"$ref": ref})
        return ref

    def text(self, text, box, label="text", page=1, parent="#/body") -> str:
        ref = f"#/texts/{len(self.d['texts'])}"
        self.d["texts"].append({"self_ref": ref, "parent": {"$ref": parent}, "children": [],
                                "content_layer": "body", "label": label,
                                "prov": self._prov(page, box, len(text)), "orig": text, "text": text})
        self._node(parent)["children"].append({"$ref": ref})
        return ref

    def picture(self, box, page=1) -> str:
        ref = f"#/pictures/{len(self.d['pictures'])}"
        self.d["pictures"].append({"self_ref": ref, "parent": {"$ref": "#/body"}, "children": [],
                                   "content_layer": "body", "label": "picture",
                                   "prov": self._prov(page, box), "captions": [], "references": [],
                                   "footnotes": []})
        self.d["body"]["children"].append({"$ref": ref})
        return ref

    def table(self, box, page=1) -> str:
        ref = f"#/tables/{len(self.d['tables'])}"
        self.d["tables"].append({"self_ref": ref, "parent": {"$ref": "#/body"}, "children": [],
                                 "content_layer": "body", "label": "table",
                                 "prov": self._prov(page, box), "captions": [], "references": [],
                                 "footnotes": [],
                                 "data": {"table_cells": [], "num_rows": 0, "num_cols": 0, "grid": []}})
        self.d["body"]["children"].append({"$ref": ref})
        return ref

    def link(self, owner: str, text_ref: str):
        """Link a caption in the input the way Docling does: owner.captions, owner.children, text.parent."""
        node = self._node(owner)
        node["captions"].append({"$ref": text_ref})
        node["children"].append({"$ref": text_ref})
        t = self._node(text_ref)
        old = self._node(t["parent"]["$ref"])
        old["children"] = [c for c in old["children"] if c["$ref"] != text_ref]
        t["parent"] = {"$ref": owner}


def run_cli(tmp: Path, docs: list[Doc], out="out", extra=()) -> dict[str, dict]:
    """Write docs to tmp/in, a tmp splits.json (all docs in dev), run the CLI, return {name: output json}."""
    in_dir = tmp / "in"
    in_dir.mkdir(exist_ok=True)
    for doc in docs:
        (in_dir / f"{doc.name}.json").write_text(json.dumps(doc.d))
    splits = tmp / "splits.json"
    splits.write_text(json.dumps({"dev": [d.name for d in docs], "test": []}))
    proc = subprocess.run(
        [sys.executable, "-m", "src.captioning", "rules", "--split", "dev", "--data", str(tmp),
         "--input", "in", "--out", out, "--splits", str(splits), *extra],
        cwd=REPO, capture_output=True, text=True,
    )
    assert proc.returncode == 0, proc.stderr
    return {d.name: json.loads((tmp / out / f"{d.name}.json").read_text()) for d in docs}


def caps(out: dict, pic: str) -> list[str]:
    i = int(pic.split("/")[-1])
    return [c["$ref"] for c in out["pictures"][i]["captions"]]


def text_of(out: dict, ref: str) -> dict:
    return out["texts"][int(ref.split("/")[-1])]


# A picture 300 pt tall, 400 pt wide, centred on the page.
PIC = (100.0, 650.0, 500.0, 350.0)


def below(gap, h=12.0, l=150.0, r=450.0, box=PIC):
    return (l, box[3] - gap, r, box[3] - gap - h)


def above(gap, h=12.0, l=150.0, r=450.0, box=PIC):
    return (l, box[1] + gap + h, r, box[1] + gap)


# ---------- output is a copy with only captions / parent changed ----------


def _rich_doc() -> tuple[Doc, dict]:
    d = Doc("rich", pages=2)
    d.text("Technical Report", (70, 760, 300, 745), label="page_header")
    d.text("1 Introduction", (70, 720, 300, 705), label="section_header")
    p0 = d.picture(PIC)
    cap0 = d.text("Figure 1: Property location map", below(8), label="caption")
    wrong = d.text("The property is located in Quebec.", (70, 200, 540, 150))
    d.link(p0, wrong)  # wrong link in the input
    g = d.group()
    d.text("first bullet", (90, 140, 500, 130), label="list_item", parent=g)
    d.text("second bullet", (90, 125, 500, 115), label="list_item", parent=g)
    t0 = d.table((100, 650, 500, 400), page=2)
    tcap = d.text("Table 1: Drill results", (150, 662, 450, 652), label="caption", page=2)
    d.link(t0, tcap)
    return d, {"p0": p0, "cap0": cap0, "wrong": wrong, "t0": t0, "tcap": tcap}


def test_only_captions_and_parents_change(tmp_path):
    d, r = _rich_doc()
    before = copy.deepcopy(d.d)
    out = run_cli(tmp_path, [d])["rich"]

    assert [t["self_ref"] for t in out["texts"]] == [t["self_ref"] for t in before["texts"]]
    for a, b in zip(out["texts"], before["texts"]):
        assert (a["text"], a["orig"], a["label"], a["prov"]) == (b["text"], b["orig"], b["label"], b["prov"])
    assert out["tables"] == before["tables"]
    assert out["pages"] == before["pages"]

    norm_out, norm_in = copy.deepcopy(out), copy.deepcopy(before)
    for doc in (norm_out, norm_in):
        for p in doc["pictures"]:
            p["captions"] = None
        for t in doc["texts"]:
            t["parent"] = None
        for node in [doc["body"], doc["furniture"], *doc["groups"], *doc["pictures"], *doc["texts"], *doc["tables"]]:
            node["children"] = None
    assert norm_out == norm_in

    # parent and children agree, for every text
    def node(ref):
        if ref in ("#/body", "#/furniture"):
            return out[ref[2:]]
        _, kind, i = ref.split("/")
        return out[kind][int(i)]

    for t in out["texts"]:
        kids = [c["$ref"] for c in node(t["parent"]["$ref"])["children"]]
        assert kids.count(t["self_ref"]) == 1, t["self_ref"]
    for container in [out["body"], out["furniture"], *out["groups"], *out["pictures"], *out["texts"], *out["tables"]]:
        for c in container["children"]:
            if c["$ref"].startswith("#/texts/"):
                assert text_of(out, c["$ref"])["parent"]["$ref"] == container["self_ref"], c["$ref"]

    # the unlinked caption goes back into the picture's container, right after the picture
    pic_parent = out["pictures"][0]["parent"]["$ref"]
    assert text_of(out, r["wrong"])["parent"]["$ref"] == pic_parent
    kids = [c["$ref"] for c in node(pic_parent)["children"]]
    assert kids.index(r["wrong"]) == kids.index(r["p0"]) + 1
    assert r["wrong"] not in [c["$ref"] for c in out["pictures"][0]["children"]]


def test_rich_doc_links_real_caption_and_unlinks_body_text(tmp_path):
    d, r = _rich_doc()
    out = run_cli(tmp_path, [d])["rich"]
    assert caps(out, r["p0"]) == [r["cap0"]]
    assert text_of(out, r["cap0"])["parent"]["$ref"] == r["p0"]
    # the body text that was wrongly linked is unlinked, so its parent must no longer be the picture
    assert text_of(out, r["wrong"])["parent"]["$ref"] != r["p0"]


# ---------- layout proximity ----------


def test_proximity(tmp_path):
    docs, pics = [], {}
    for name, box in [
        ("cap_below", below(8)),
        ("cap_above", above(9)),
        ("cap_far", below(200)),
        ("cap_no_overlap", (520.0, 340.0, 600.0, 328.0)),  # right of the picture, directly at its bottom
    ]:
        d = Doc(name)
        p = d.picture(PIC)
        c = d.text("Figure 2: Geology of the property", box, label="caption")
        docs.append(d)
        pics[name] = (p, c)
    out = run_cli(tmp_path, docs)
    assert caps(out["cap_below"], *pics["cap_below"][:1]) == [pics["cap_below"][1]]
    assert caps(out["cap_above"], *pics["cap_above"][:1]) == [pics["cap_above"][1]]
    assert caps(out["cap_far"], pics["cap_far"][0]) == []
    assert caps(out["cap_no_overlap"], pics["cap_no_overlap"][0]) == []


# ---------- tables ----------


def test_table_n_block_never_linked_to_picture(tmp_path):
    d = Doc("table_n")
    p = d.picture(PIC)
    d.text("Table 3: Summary of drill holes", below(6), label="caption")
    d2 = Doc("table_n_text")
    p2 = d2.picture(PIC)
    d2.text("TABLE 3 Summary of drill holes", above(6), label="text")
    out = run_cli(tmp_path, [d, d2])
    assert caps(out["table_n"], p) == []
    assert caps(out["table_n_text"], p2) == []


def test_caption_linked_to_table_never_taken(tmp_path):
    d = Doc("table_linked")
    p = d.picture(PIC)
    tbl = d.table((100, 330, 500, 100))
    c = d.text("Figure 4: Assay results by zone", below(6), label="caption")
    d.link(tbl, c)
    before_tables = copy.deepcopy(d.d["tables"])
    out = run_cli(tmp_path, [d])["table_linked"]
    assert caps(out, p) == []
    assert out["tables"] == before_tables
    assert text_of(out, c)["parent"]["$ref"] == tbl


# ---------- patterns ----------


def test_body_mentions_not_linked_when_real_caption_near(tmp_path):
    d = Doc("mentions")
    p = d.picture(PIC)
    m1 = d.text("In Figure 7-7, the drill holes are shown along the strike of the deposit.", below(4, l=100, r=500))
    real = d.text("Figure 16-19: Longitudinal section of the mine", below(20), label="caption")
    m2 = d.text("Figure 16-19 summarizes the mine plan and the stopes planned for each year of the life of mine.",
                above(5, l=100, r=500))
    d.link(p, m1)  # Docling linked the mention
    out = run_cli(tmp_path, [d])["mentions"]
    assert caps(out, p) == [real]
    assert m1 not in caps(out, p) and m2 not in caps(out, p)


def test_accepted_patterns(tmp_path):
    docs, exp = [], {}
    for name, txt, label in [
        ("upper_dotted", "FIGURE 8.1 Regional geology of the Northern belt", "text"),
        ("fig_abbrev", "Fig. 3 Drill hole location plan", "caption"),
        ("photo", "Photo 1: Outcrop of the main vein", "section_header"),
    ]:
        d = Doc(name)
        p = d.picture(PIC)
        c = d.text(txt, below(7), label=label)
        docs.append(d)
        exp[name] = (p, c)
    out = run_cli(tmp_path, docs)
    for name, (p, c) in exp.items():
        assert caps(out[name], p) == [c], name


# ---------- assignment ----------


def test_stacked_pictures_no_off_by_one(tmp_path):
    d = Doc("stacked")
    a_box = (100.0, 740.0, 500.0, 560.0)
    b_box = (100.0, 520.0, 500.0, 340.0)
    pa = d.picture(a_box)
    ca = d.text("Figure 5: Plan view of the deposit", below(8, box=a_box), label="caption")  # 20 pt above B too
    pb = d.picture(b_box)
    cb = d.text("Figure 6: Cross-section A-A'", below(8, box=b_box), label="caption")
    d.link(pa, cb)  # input has the shift
    out = run_cli(tmp_path, [d])["stacked"]
    assert caps(out, pa) == [ca]
    assert caps(out, pb) == [cb]


# ---------- integrity ----------


def test_refs_exist_and_parents_consistent(tmp_path):
    d, _ = _rich_doc()
    d2 = Doc("stacked2")
    a_box = (100.0, 740.0, 500.0, 560.0)
    b_box = (100.0, 520.0, 500.0, 340.0)
    pa = d2.picture(a_box)
    d2.text("Figure 5: Plan view", below(8, box=a_box), label="caption")
    pb = d2.picture(b_box)
    cb = d2.text("Figure 6: Section", below(8, box=b_box), label="caption")
    d2.link(pa, cb)
    out = run_cli(tmp_path, [d, d2])
    for name, src in (("rich", d.d), ("stacked2", d2.d)):
        o = out[name]
        refs = {t["self_ref"] for t in o["texts"]}
        linked = {}
        for p in o["pictures"]:
            for c in p["captions"]:
                assert c["$ref"] in refs
                linked.setdefault(c["$ref"], p["self_ref"])
        for ref, pic in linked.items():
            assert text_of(o, ref)["parent"]["$ref"] == pic
        input_linked = {c["$ref"]: p["self_ref"] for p in src["pictures"] for c in p["captions"]}
        for t_in, t_out in zip(src["texts"], o["texts"]):
            if t_in["self_ref"] not in linked and t_in["self_ref"] not in input_linked:
                assert t_out["parent"] == t_in["parent"], (name, t_in["self_ref"])
        for ref, pic in input_linked.items():
            if ref not in linked:
                assert text_of(o, ref)["parent"]["$ref"] != pic, (name, ref)


# ---------- determinism and edge cases ----------


def test_deterministic(tmp_path):
    d, _ = _rich_doc()
    d2 = Doc("stacked3")
    a_box = (100.0, 740.0, 500.0, 560.0)
    b_box = (100.0, 520.0, 500.0, 340.0)
    d2.picture(a_box)
    d2.text("Figure 5: Plan view", below(8, box=a_box), label="caption")
    d2.picture(b_box)
    d2.text("Figure 6: Section", below(8, box=b_box), label="caption")
    run_cli(tmp_path, [d, d2], out="o1")
    run_cli(tmp_path, [d, d2], out="o2")
    for n in ("rich", "stacked3"):
        assert (tmp_path / "o1" / f"{n}.json").read_bytes() == (tmp_path / "o2" / f"{n}.json").read_bytes()


def test_no_pictures_or_no_texts(tmp_path):
    a = Doc("no_pictures")
    a.text("Figure 1: orphan caption", (100, 400, 400, 388), label="caption")
    b = Doc("no_texts")
    b.picture(PIC)
    c = Doc("empty")
    out = run_cli(tmp_path, [a, b, c])
    assert out["no_pictures"] == a.d
    assert out["no_texts"] == b.d
    assert out["empty"] == c.d
