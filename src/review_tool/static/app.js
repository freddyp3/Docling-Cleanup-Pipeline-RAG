"use strict";
pdfjsLib.GlobalWorkerOptions.workerSrc =
  "https://cdnjs.cloudflare.com/ajax/libs/pdf.js/3.11.174/pdf.worker.min.js";

const FURNITURE = [
  { key: "1", value: "logo", label: "Logo" },
  { key: "2", value: "header_footer", label: "Header/footer" },
  { key: "3", value: "decorative", label: "Decorative" },
  { key: "4", value: "other", label: "Other" },
  { key: "0", value: "none", label: "Not furniture" },
];
const FURN_LABEL = Object.fromEntries(FURNITURE.map((f) => [f.value, f.label]));
const CAPTION_RE = /^\s*(fig(ure|\.)?|figura|table|tableau|tab\.|exhibit|chart|graph|graphique|plate|map|carte|photo)\b/i;

const S = {
  tab: "furniture",
  groups: [],
  figures: [],
  checks: [], // checklists from 03_manual_refined/checks/
  docs: new Map(), // stem -> doc JSON (with annotations)
  summary: null,
  filters: {
    furniture: { status: "undecided", layer: "any" },
    figures: { status: "unreviewed", doc: "" },
    fix: { status: "unfixed", verdict: "any", doc: "" },
    checks: { list: "", status: "unchecked" },
    covers: { pages: "3", status: "unreviewed" },
  },
  covers: null, // Cover pages tab: {split, max_pages, keywords, pages}
  list: [],
  sel: 0,
  member: 0, // selected member within a group
  fixCaptions: null, // working caption selection in the fix tab...
  fixFor: null, // ...and the item (key) it belongs to
  fixText: "", // typed caption being edited for the same item
  renderSeq: 0, // bumped on every detail render; stale async renders check it and bail
  shown: null, // the item whose detail is fully on screen (keys act on this one only)
  noteDraft: null, // {key, value}: note text typed but not saved yet, kept across redraws
  // By document: the document and page being reviewed, and the server's answer for that page.
  by: { doc: null, page: 1, pages: {}, data: null, loadSeq: 0, pdfFor: null, bodyFor: null },
};

// ---------- actions ----------
// Every change goes through one queue, so saves and undos reach the server in the order you pressed them.
let actionChain = Promise.resolve();
let actionsPending = 0;
function enqueue(fn) {
  actionsPending++;
  const run = actionChain
    .then(fn)
    .catch((err) => toast(`Not saved: ${err.message}`))
    .finally(() => { actionsPending--; });
  actionChain = run;
  return run;
}

// A decision key is ignored while an earlier change is still saving, so one press = one decision on
// the item you are looking at, never a second decision on the same item.
function decideAction(fn) {
  if (actionsPending > 0) { toast("Still saving the last change…"); return false; }
  enqueue(fn);
  return true;
}

// The item on screen, or null while its detail is still loading.
function shownItem() {
  const item = S.list[S.sel];
  return item && S.shown === item ? item : null;
}
const stale = (seq) => seq !== S.renderSeq;

// ---------- helpers ----------
const $ = (id) => document.getElementById(id);
const esc = (s) => String(s ?? "").replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" })[c]);
const enc = encodeURIComponent;
const thumb = (doc, idx) => `/thumb/${enc(doc)}/${idx}.png`;

function shortDoc(stem) {
  const id = stem.slice(0, 9);
  const name = stem.slice(10).split("_(")[0].split("_").slice(0, 3).join(" ");
  const date = (stem.match(/\)_(\d{2})(\d{2})(\d{4})_/) || []).slice(1);
  return `${id} ${name}${date.length ? ` (${date[2]}-${date[1]}-${date[0]})` : ""}`;
}

async function api(path, body) {
  const res = await fetch(path, body ? { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) } : {});
  const data = await res.json();
  if (!res.ok) throw new Error(data.error || res.statusText);
  return data;
}

async function getDoc(stem) {
  if (!S.docs.has(stem)) {
    const d = await api(`/api/doc/${enc(stem)}`);
    d.textByRef = Object.fromEntries(d.texts.map((t) => [t.ref, t]));
    S.docs.set(stem, d);
  }
  return S.docs.get(stem);
}

function setEntry(doc, ref, entry) {
  const d = S.docs.get(doc);
  if (d) d.annotations[ref] = entry;
}

// ---------- PDF viewer ----------
const V = {
  pdfs: new Map(), // stem -> Promise<PDFDocumentProxy>
  doc: null, page: 1, itemPage: 1, zoom: 1, task: null,
  overlay: () => [], // function(page) -> list of boxes
  onTextClick: null,
};

function loadPdf(stem) {
  if (!V.pdfs.has(stem)) {
    if (V.pdfs.size >= 4) {
      const [oldest, p] = V.pdfs.entries().next().value;
      V.pdfs.delete(oldest);
      p.then((pdf) => pdf.destroy()).catch(() => {});
    }
    V.pdfs.set(stem, pdfjsLib.getDocument({ url: `/pdf/${enc(stem)}`, disableRange: true, disableStream: true }).promise);
  }
  return V.pdfs.get(stem);
}

async function showPdf(doc, page, overlay, onTextClick = null) {
  V.doc = doc; V.page = page; V.itemPage = page; V.overlay = overlay; V.onTextClick = onTextClick;
  await renderPage(true);
}

async function renderPage(scrollToItem = false) {
  if (S.tab === "tables") return TABS.tables.redraw(scrollToItem);
  const { doc, page } = V;
  if (!doc) return;
  const d = await getDoc(doc);
  const pdf = await loadPdf(doc);
  if (doc !== V.doc || page !== V.page) return; // superseded
  const nPages = pdf.numPages;
  $("pg-label").textContent = `p. ${page} / ${nPages}`;
  $("pdf-doc").textContent = shortDoc(doc);
  $("pdf-doc").title = doc;

  const p = await pdf.getPage(page);
  if (doc !== V.doc || page !== V.page) return;
  const base = p.getViewport({ scale: 1 });
  const avail = $("pdf-scroll").clientWidth - 20;
  const scale = (avail / base.width) * V.zoom;
  const vp = p.getViewport({ scale });
  const dpr = window.devicePixelRatio || 1;
  const canvas = $("pdf-canvas");
  canvas.width = Math.floor(vp.width * dpr);
  canvas.height = Math.floor(vp.height * dpr);
  canvas.style.width = `${vp.width}px`;
  canvas.style.height = `${vp.height}px`;
  $("pdf-page").style.width = `${vp.width}px`;
  if (V.task) V.task.cancel();
  V.task = p.render({ canvasContext: canvas.getContext("2d"), viewport: vp, transform: dpr !== 1 ? [dpr, 0, 0, dpr, 0, 0] : null });
  V.task.promise.catch(() => {});

  // Docling boxes are in Docling's page size; map them onto the rendered canvas.
  const [dw, dh] = d.pages[page] || [base.width, base.height];
  const sx = vp.width / dw, sy = vp.height / dh;
  const ov = $("overlay");
  ov.innerHTML = "";
  let focus = null;
  for (const b of V.overlay(page, d)) {
    const el = document.createElement("div");
    el.className = `box ${b.cls}`;
    const [x0, y0, x1, y1] = b.bbox;
    Object.assign(el.style, { left: `${x0 * sx - 2}px`, top: `${y0 * sy - 2}px`, width: `${(x1 - x0) * sx + 4}px`, height: `${(y1 - y0) * sy + 4}px` });
    if (b.title) el.title = b.title;
    if (b.ref && V.onTextClick) el.onclick = () => V.onTextClick(b.ref);
    ov.appendChild(el);
    if (b.focus) focus = el;
  }
  if (scrollToItem && focus) focus.scrollIntoView({ block: "center", inline: "center" });
}

function gotoPage(delta) {
  if (S.tab === "tables") return TABS.tables.shiftBy(delta);
  if (!V.doc) return;
  loadPdf(V.doc).then((pdf) => {
    const next = Math.min(pdf.numPages, Math.max(1, V.page + delta));
    if (next !== V.page) { V.page = next; renderPage(); }
  });
}
$("pg-prev").onclick = () => gotoPage(-1);
$("pg-next").onclick = () => gotoPage(1);
$("pg-back").onclick = () => { if (S.tab === "tables") return TABS.tables.shiftBy(0, true); V.page = V.itemPage; renderPage(true); };
$("zoom-in").onclick = () => { V.zoom = Math.min(4, V.zoom * 1.25); renderPage(true); };
$("zoom-out").onclick = () => { V.zoom = Math.max(0.5, V.zoom / 1.25); renderPage(true); };
let resizeTimer;
window.addEventListener("resize", () => { clearTimeout(resizeTimer); resizeTimer = setTimeout(() => renderPage(), 200); });

// Overlay for one highlighted picture: its captions in green, other pictures dashed.
function pictureOverlay(doc, idx, captions, { clickableTexts = false } = {}) {
  return (page, d) => {
    const boxes = [];
    if (clickableTexts) {
      for (const t of d.texts) {
        if (t.page !== page || captions.includes(t.ref)) continue;
        boxes.push({ bbox: t.bbox, cls: `text${CAPTION_RE.test(t.text) || t.label === "caption" ? " caplabel" : ""}`, ref: t.ref, title: `${t.label}: ${t.text}` });
      }
    }
    for (const p of d.pictures) {
      if (p.page === page && p.idx !== idx) boxes.push({ bbox: p.bbox, cls: "otherpic" });
    }
    for (const ref of captions) {
      const t = d.textByRef[ref];
      if (t && t.page === page) boxes.push({ bbox: t.bbox, cls: clickableTexts ? "text cap" : "cap", ref, title: t.text });
    }
    const pic = d.pictures[idx];
    if (pic.page === page) boxes.push({ bbox: pic.bbox, cls: "pic", focus: true });
    return boxes;
  };
}

// ---------- tabs ----------
const TABS = {};

function setTab(tab) {
  S.tab = tab;
  for (const b of document.querySelectorAll("#tabs button")) b.classList.toggle("active", b.dataset.tab === tab);
  document.querySelector("main").classList.toggle("bydoc", tab === "bydoc");
  document.querySelector("main").classList.toggle("tables", tab === "tables");
  TABS.tables.current = null;
  $("pair-pages").innerHTML = "";
  $("bydoc-bar").hidden = tab !== "bydoc";
  $("pic-controls").innerHTML = "";
  S.sel = 0;
  S.fixFor = null;
  // The old tab's items are gone: no key may act on them while the new tab is loading.
  S.list = [];
  S.shown = null;
  S.renderSeq++;
  TABS[tab].enter();
}
for (const b of document.querySelectorAll("#tabs button")) b.onclick = () => setTab(b.dataset.tab);

function renderFilters(defs) {
  const f = S.filters[S.tab];
  $("filters").innerHTML = defs
    .map((d) => `<label>${esc(d.label)}<select data-k="${d.key}">${d.options
      .map(([v, l]) => `<option value="${esc(v)}"${f[d.key] === v ? " selected" : ""}>${esc(l)}</option>`).join("")}</select></label>`)
    .join("");
  for (const s of $("filters").querySelectorAll("select")) {
    s.onchange = () => { f[s.dataset.k] = s.value; S.sel = 0; s.blur(); refreshList(); };
  }
}

function docOptions() {
  return [["", "All docs"], ...S.summary.docs.map((d) => [d.doc, shortDoc(d.doc)])];
}

function refreshList(keepKey = null) {
  const tab = TABS[S.tab];
  S.list = tab.filter();
  if (keepKey != null) {
    const i = S.list.findIndex((x) => tab.key(x) === keepKey);
    if (i >= 0) S.sel = i;
  }
  S.sel = Math.max(0, Math.min(S.sel, S.list.length - 1));
  $("list-count").textContent = tab.count ? tab.count(S.list.length) : `${S.list.length} item${S.list.length === 1 ? "" : "s"}`;
  const html = S.list.map((x, i) => `<div class="row${i === S.sel ? " sel" : ""}" data-i="${i}">${tab.row(x)}</div>`);
  $("list").innerHTML = html.join("");
  for (const r of $("list").querySelectorAll(".row")) r.onclick = () => select(+r.dataset.i);
  showSelected();
}

function select(i) {
  if (!S.list.length) return;
  S.sel = Math.max(0, Math.min(i, S.list.length - 1));
  S.member = 0;
  for (const r of $("list").querySelectorAll(".row")) r.classList.toggle("sel", +r.dataset.i === S.sel);
  const row = $("list").querySelector(`.row[data-i="${S.sel}"]`);
  if (row) row.scrollIntoView({ block: "nearest" });
  showSelected();
}

function showSelected() {
  const seq = ++S.renderSeq;
  S.shown = null;
  const item = S.list[S.sel];
  if (!item) {
    if (TABS[S.tab].empty) { TABS[S.tab].empty(); return; }
    $("detail-pane").innerHTML = `<p class="hint">Nothing here with these filters.</p>`;
    $("overlay").innerHTML = "";
    return;
  }
  TABS[S.tab].detail(item, seq);
}

// After a decision: move to the next item. If the decided item dropped out of the
// filtered list, the next item is now at the same position. `pos` is where the item was
// when you pressed the key (S.sel may have moved since, e.g. with j/k during the save).
function advance(tab, item, pos) {
  const key = tab.key(item);
  S.list = tab.filter();
  const still = S.list.findIndex((x) => tab.key(x) === key);
  S.sel = still >= 0 ? still + 1 : pos;
  refreshList();
  updateStats();
}

// ---------- tab: furniture groups ----------
TABS.furniture = {
  key: (g) => g.id,
  async enter() {
    S.groups = await api("/api/groups");
    renderFilters([
      { key: "status", label: "Status", options: [["undecided", "Undecided"], ["decided", "Decided"], ["conflict", "Partial / mixed"], ["all", "All"]] },
      { key: "layer", label: "02 says", options: [["any", "Any"], ["furniture", "All furniture"], ["body", "All body"], ["split", "Split"]] },
    ]);
    refreshList();
  },
  filter() {
    const f = S.filters.furniture;
    return S.groups.filter((g) => {
      const st = g.decision == null ? "undecided" : g.decision === "partial" || g.decision === "mixed" ? "conflict" : "decided";
      if (f.status !== "all" && !(f.status === st || (f.status === "undecided" && st === "conflict"))) return false;
      const lay = g.furniture02 === g.size ? "furniture" : g.furniture02 === 0 ? "body" : "split";
      return f.layer === "any" || f.layer === lay;
    });
  },
  row(g) {
    const [doc, idx] = g.rep;
    const dec = g.decision == null ? "" : `<span class="badge ${g.decision === "partial" || g.decision === "mixed" ? "warn" : "done"}">${esc(FURN_LABEL[g.decision] || g.decision)}</span>`;
    const odd = g.n_odd ? ` <span class="badge warn" title="pictures that look different from the rest">⚠ ${g.n_odd} odd</span>` : "";
    return `<img loading="lazy" src="${thumb(doc, idx)}"><div class="meta"><div>×${g.size} · ${g.n_docs} doc${g.n_docs > 1 ? "s" : ""} ${dec}${odd}</div>
      <div class="sub">02: ${g.furniture02} furniture / ${g.size - g.furniture02} body</div></div>`;
  },
  detail(g, seq) {
    const LIMIT = 150;
    const shown = g.showAll ? g.members : g.members.slice(0, LIMIT);
    const conflict = g.decision === "partial" || g.decision === "mixed";
    $("detail-pane").innerHTML = `
      <h2>${g.size} picture${g.size > 1 ? "s" : ""} in ${g.n_docs} doc${g.n_docs > 1 ? "s" : ""}</h2>
      <div class="sub">02: ${g.furniture02} furniture / ${g.size - g.furniture02} body${conflict ? ` · <span class="warn-text">members have different decisions (${g.decision})</span>` : ""}</div>
      ${g.n_odd ? `<p class="warn-text">⚠ ${g.n_odd} picture${g.n_odd > 1 ? "s look" : " looks"} different from the rest (very different size on the page, or 02 put ${g.n_odd > 1 ? "them" : "it"} in a different layer). Shown first with an orange border: check ${g.n_odd > 1 ? "them" : "it"} before deciding, and ✕ any that don't belong.</p>` : ""}
      <div class="actions">${FURNITURE.map((f) => `<button data-v="${f.value}" class="${g.decision === f.value ? "active" : ""}"><kbd>${f.key}</kbd>${f.label}</button>`).join("")}</div>
      <p class="hint">Click a picture to see it in its PDF. ✕ = it doesn't belong in this group (it will be reviewed on its own).</p>
      <div class="grid">${shown.map(([doc, idx], i) => `
        <div class="member${i === S.member ? " sel" : ""}${i < g.n_odd ? " odd" : ""}" data-i="${i}" title="${esc(doc)}">
          <img loading="lazy" src="${thumb(doc, idx)}">
          ${g.size > 1 ? `<button class="wrong" data-i="${i}" title="Wrong group">✕</button>` : ""}
          <div class="sub">${esc(shortDoc(doc).slice(0, 26))}</div>
        </div>`).join("")}</div>
      ${!g.showAll && g.members.length > LIMIT ? `<p><button id="show-all">Show all ${g.members.length}</button></p>` : ""}`;
    for (const b of $("detail-pane").querySelectorAll(".actions button")) b.onclick = () => this.decide(b.dataset.v);
    for (const m of $("detail-pane").querySelectorAll(".member")) {
      m.onclick = () => { S.member = +m.dataset.i; showSelected(); };
    }
    for (const w of $("detail-pane").querySelectorAll(".wrong")) {
      w.onclick = (e) => { e.stopPropagation(); this.ungroup(g, +w.dataset.i); };
    }
    const sa = $("show-all");
    if (sa) sa.onclick = () => { g.showAll = true; showSelected(); };
    S.shown = g;
    const [doc, idx] = g.members[Math.min(S.member, g.members.length - 1)];
    getDoc(doc).then((d) => { if (!stale(seq)) showPdf(doc, d.pictures[idx].page, pictureOverlay(doc, idx, [])); });
  },
  decide(value) {
    const g = shownItem();
    if (!g) return;
    const pos = S.sel;
    decideAction(async () => {
      await api("/api/group_decide", { group: g.id, furniture: value });
      g.decision = value;
      for (const [doc, idx] of g.members) {
        const d = S.docs.get(doc);
        if (d) d.annotations[d.pictures[idx].ref] = { ...(d.annotations[d.pictures[idx].ref] || {}), furniture: value, furniture_source: "group" };
      }
      advance(this, g, pos);
    });
  },
  ungroup(g, i) {
    if (shownItem() !== g) return;
    const [doc, idx] = g.members[i];
    decideAction(async () => {
      const r = await api("/api/ungroup", { doc, idx });
      const d = S.docs.get(doc);
      if (d) d.annotations[d.pictures[idx].ref] = r.entry;
      S.groups = await api("/api/groups");
      S.member = Math.max(0, i - 1);
      refreshList(g.id);
      updateStats();
    });
  },
  key_(e) {
    const f = FURNITURE.find((x) => x.key === e.key);
    if (f) { this.decide(f.value); return true; }
    return false;
  },
};

// ---------- typed caption ----------
// For caption text you can't click: Docling has no text item for it (dropped, merged with other
// text, or garbled by OCR). Saved as caption_text next to the clicked captions.
const savedText = (e) => (e.fixed && e.caption_text) || "";

function typedCaptionBox() {
  return `<label class="hint">Typed caption (only for text you can't click: not extracted, merged or garbled)
    <input id="typed-cap" type="text" value="${esc(S.fixText)}" placeholder="e.g. Figure 7-10 Photo 7. …"></label>`;
}

// onChange runs on every keystroke (to update the save button); Enter saves, Escape leaves the box.
function bindTypedCaption(onChange, onSave) {
  const el = $("typed-cap");
  el.oninput = () => { S.fixText = el.value; onChange(); };
  el.onkeydown = (e) => {
    if (e.key === "Enter") { e.preventDefault(); el.blur(); onSave(); }
    if (e.key === "Escape") el.blur();
  };
}

// ---------- tab: figures & captions ----------
async function captionTexts(doc, refs) {
  const d = await getDoc(doc);
  return refs.map((r) => d.textByRef[r]?.text ?? r);
}

function figureCaptions(d, idx) {
  const pic = d.pictures[idx];
  const e = d.annotations[pic.ref] || {};
  return e.fixed ? e.captions : pic.captions02;
}

const VERDICT_BADGE = { correct: "done", intended: "done", incorrect: "bad", missing: "bad" };

function figureRow(f) {
  const v = f.verdict ? `<span class="badge ${f.fixed ? "done" : VERDICT_BADGE[f.verdict]}">${esc(f.verdict)}${f.fixed ? " · fixed" : ""}</span>` : "";
  return `<img loading="lazy" src="${thumb(f.doc, f.idx)}"><div class="meta"><div>${esc(shortDoc(f.doc))}</div>
    <div class="sub">p. ${f.page} · ${f.has_caption ? "caption" : "no caption"}${f.added_by_02 ? " · added by 02" : ""} ${v}</div></div>`;
}

async function figureHeader(f, d) {
  const pic = d.pictures[f.idx];
  const e = d.annotations[pic.ref] || {};
  return `<h2>${esc(shortDoc(f.doc))} · p. ${f.page}</h2>
    <div class="sub">${esc(pic.ref)} · ${pic.img_w}×${pic.img_h}px · ${(pic.area_frac * 100).toFixed(1)}% of page
      ${f.added_by_02 ? ' · <span class="warn-text">caption added by 02 post-processing</span>' : ""}
      ${e.caption_verdict ? ` · verdict: <b>${esc(e.caption_verdict)}</b>${e.fixed ? " (fixed)" : ""}` : ""}</div>
    <img class="big-thumb" src="${thumb(f.doc, f.idx)}">`;
}

const figKey = (f) => `${f.doc}#${f.idx}`;

// The note box shows unsaved typed text if there is any, so a redraw (e.g. clicking the PDF)
// never wipes what you typed.
function noteBox(f, d) {
  const e = d.annotations[d.pictures[f.idx].ref] || {};
  const draft = S.noteDraft && S.noteDraft.key === figKey(f) ? S.noteDraft.value : null;
  const wasFocused = document.activeElement && document.activeElement.id === "note" && draft != null;
  return `<label class="hint">Note (why it changed)<textarea id="note"${wasFocused ? " data-refocus" : ""}>${esc(draft ?? e.note ?? "")}</textarea></label>`;
}

function bindNote(f, d) {
  const ta = $("note");
  const key = figKey(f);
  if (ta.hasAttribute("data-refocus")) { ta.focus(); ta.setSelectionRange(ta.value.length, ta.value.length); }
  ta.oninput = () => { S.noteDraft = { key, value: ta.value }; };
  ta.onchange = () => {
    const value = ta.value;
    enqueue(async () => {
      const r = await api("/api/picture", { doc: f.doc, idx: f.idx, fields: { note: value || null } });
      setEntry(f.doc, d.pictures[f.idx].ref, r.entry);
      if (S.noteDraft && S.noteDraft.key === key && S.noteDraft.value === value) S.noteDraft = null;
    });
  };
  ta.onkeydown = (e) => { if (e.key === "Escape") ta.blur(); };
}

async function saveFigure(f, fields, tab, pos) {
  const d = await getDoc(f.doc);
  const r = await api("/api/picture", { doc: f.doc, idx: f.idx, fields });
  setEntry(f.doc, d.pictures[f.idx].ref, r.entry);
  S.figures = await api("/api/figures");
  advance(tab, f, pos);
}

// A decision on the figure on screen (ignored while it is still loading or another save is running).
function decideFigure(f, fields, tab) {
  if (!f || shownItem() !== f) return false;
  const pos = S.sel;
  return decideAction(() => saveFigure(f, fields, tab, pos));
}

// Picture is actually furniture: pull it out of its group and set its category.
function reclassify(f, value, tab) {
  return decideFigure(f, { furniture: value, furniture_source: "single", ungrouped: true }, tab);
}

TABS.figures = {
  key: (f) => `${f.doc}#${f.idx}`,
  async enter() {
    S.summary = S.summary || (await api("/api/summary"));
    S.figures = await api("/api/figures");
    renderFilters([
      { key: "status", label: "Status", options: [["unreviewed", "Unreviewed"], ["all", "All"], ["correct", "Correct"], ["incorrect", "Incorrect"], ["intended", "No caption: intended"], ["missing", "No caption: missing"]] },
      { key: "doc", label: "Document", options: docOptions() },
    ]);
    refreshList();
  },
  filter() {
    const f = S.filters.figures;
    return S.figures.filter((x) =>
      (!f.doc || x.doc === f.doc) &&
      (f.status === "all" || (f.status === "unreviewed" ? !x.verdict : x.verdict === f.status)));
  },
  row: figureRow,
  async detail(f, seq) {
    const d = await getDoc(f.doc);
    const caps = figureCaptions(d, f.idx);
    const e = d.annotations[d.pictures[f.idx].ref] || {};
    const texts = [...(await captionTexts(f.doc, caps)), ...(savedText(e) ? [`${savedText(e)} (typed)`] : [])];
    const header = await figureHeader(f, d);
    if (stale(seq)) return; // you moved on while this was loading
    const btn = (k, v, label) => `<button data-v="${v}" class="${e.caption_verdict === v ? "active" : ""}"><kbd>${k}</kbd>${label}</button>`;
    $("detail-pane").innerHTML = `${header}
      ${texts.length
        ? texts.map((t) => `<div class="caption-box">${esc(t)}</div>`).join("")
        : `<div class="caption-box none">No caption assigned</div>`}
      <div class="actions">${f.has_caption
        ? btn("c", "correct", "Caption correct") + btn("x", "incorrect", "Caption incorrect")
        : btn("i", "intended", "No caption is right") + btn("m", "missing", "Caption missing")}</div>
      <div class="actions"><span class="hint">Actually furniture:</span>${FURNITURE.slice(0, 4).map((x) => `<button data-f="${x.value}"><kbd>${x.key}</kbd>${x.label}</button>`).join("")}</div>
      ${noteBox(f, d)}`;
    for (const b of $("detail-pane").querySelectorAll("button[data-v]")) b.onclick = () => decideFigure(f, { caption_verdict: b.dataset.v }, this);
    for (const b of $("detail-pane").querySelectorAll("button[data-f]")) b.onclick = () => reclassify(f, b.dataset.f, this);
    bindNote(f, d);
    S.shown = f;
    showPdf(f.doc, f.page, pictureOverlay(f.doc, f.idx, caps));
  },
  key_(e) {
    const f = shownItem();
    if (!f) return false;
    const map = f.has_caption ? { c: "correct", x: "incorrect" } : { i: "intended", m: "missing" };
    if (map[e.key]) { decideFigure(f, { caption_verdict: map[e.key] }, this); return true; }
    const fu = FURNITURE.slice(0, 4).find((x) => x.key === e.key);
    if (fu) { reclassify(f, fu.value, this); return true; }
    if (e.key === "n") { $("note").focus(); return true; }
    return false;
  },
};

// ---------- tab: fix queue ----------
TABS.fix = {
  key: (f) => `${f.doc}#${f.idx}`,
  async enter() {
    S.summary = S.summary || (await api("/api/summary"));
    S.figures = await api("/api/figures");
    renderFilters([
      { key: "status", label: "Status", options: [["unfixed", "To fix"], ["fixed", "Fixed"], ["all", "All"]] },
      { key: "verdict", label: "Verdict", options: [["any", "Incorrect + missing"], ["incorrect", "Incorrect"], ["missing", "Missing"]] },
      { key: "doc", label: "Document", options: docOptions() },
    ]);
    refreshList();
  },
  filter() {
    const f = S.filters.fix;
    return S.figures.filter((x) =>
      (x.verdict === "incorrect" || x.verdict === "missing") &&
      (f.verdict === "any" || x.verdict === f.verdict) &&
      (!f.doc || x.doc === f.doc) &&
      (f.status === "all" || (f.status === "fixed") === x.fixed));
  },
  row: figureRow,
  async detail(f, seq) {
    const d = await getDoc(f.doc);
    const pic = d.pictures[f.idx];
    const orig = await captionTexts(f.doc, pic.captions02);
    const header = await figureHeader(f, d);
    if (stale(seq)) return; // you moved on while this was loading
    // The working selection belongs to one picture; any other picture starts from its own captions.
    if (S.fixFor !== figKey(f)) {
      S.fixFor = figKey(f);
      S.fixCaptions = [...figureCaptions(d, f.idx)];
      S.fixText = savedText(d.annotations[pic.ref] || {});
    }
    const sel = S.fixCaptions;
    $("detail-pane").innerHTML = `${header}
      <div class="hint">02 caption:</div>
      ${orig.length ? orig.map((t) => `<div class="caption-box none">${esc(t)}</div>`).join("") : `<div class="caption-box none">none</div>`}
      <div class="hint" style="margin-top:8px">New caption (click text boxes on the PDF to add or remove; use ◀ ▶ for other pages):</div>
      ${sel.length ? sel.map((r) => `<div class="caption-box"><button data-rm="${esc(r)}">✕</button>${esc(d.textByRef[r]?.text ?? r)}<div class="sub">p. ${d.textByRef[r]?.page ?? "?"} · ${esc(d.textByRef[r]?.label ?? "")}</div></div>`).join("") : `<div class="caption-box none">none selected</div>`}
      ${typedCaptionBox()}
      <div class="actions">
        <button id="fix-save" class="active"><kbd>⏎</kbd>Save fix</button>
        <button id="fix-reset">Reset to 02</button>
        ${f.verdict === "missing" ? `<button id="fix-intended">Actually intended (no caption)</button>` : ""}
        ${f.verdict === "incorrect" ? `<button id="fix-correct"><kbd>c</kbd>Actually correct (keep 02)</button>` : ""}
      </div>
      ${noteBox(f, d)}`;
    for (const b of $("detail-pane").querySelectorAll("button[data-rm]")) b.onclick = () => this.toggle(b.dataset.rm);
    $("fix-save").onclick = () => this.save();
    $("fix-reset").onclick = () => { S.fixCaptions = [...pic.captions02]; S.fixText = ""; showSelected(); };
    bindTypedCaption(() => {}, () => this.save());
    const fi = $("fix-intended");
    if (fi) fi.onclick = () => { if (decideFigure(f, { caption_verdict: "intended", captions: null, caption_text: null, fixed: null }, this)) S.fixFor = null; };
    const fc = $("fix-correct");
    if (fc) fc.onclick = () => this.markCorrect();
    bindNote(f, d);
    S.shown = f;
    const keepPage = V.doc === f.doc && V.itemPage === f.page ? V.page : f.page;
    V.doc = f.doc; V.itemPage = f.page; V.page = keepPage;
    V.overlay = pictureOverlay(f.doc, f.idx, sel, { clickableTexts: true });
    V.onTextClick = (ref) => this.toggle(ref);
    renderPage(keepPage === f.page);
  },
  toggle(ref) {
    const f = shownItem();
    if (!f || S.fixFor !== figKey(f)) return;
    const i = S.fixCaptions.indexOf(ref);
    if (i >= 0) S.fixCaptions.splice(i, 1); else S.fixCaptions.push(ref);
    showSelected();
  },
  save() {
    const f = shownItem();
    if (!f || S.fixFor !== figKey(f)) return;
    // Next time this picture is shown it starts from what was saved.
    const fields = { captions: [...S.fixCaptions], caption_text: S.fixText.trim() || null, fixed: true };
    if (decideFigure(f, fields, this)) S.fixFor = null;
  },
  // The 02 caption was right after all: verdict back to correct, any saved fix dropped.
  markCorrect() {
    const f = shownItem();
    if (!f || f.verdict !== "incorrect") return;
    if (decideFigure(f, { caption_verdict: "correct", captions: null, caption_text: null, fixed: null }, this)) S.fixFor = null;
  },
  key_(e) {
    if (e.key === "Enter") { this.save(); return true; }
    if (e.key === "c" && shownItem()?.verdict === "incorrect") { this.markCorrect(); return true; }
    if (e.key === "n") { $("note").focus(); return true; }
    return false;
  },
};

// ---------- tab: checks ----------
// Lists of pictures to double-check (03_manual_refined/checks/*.json, made by scripts/make_checklists.py).
// y confirms the label; 1-4 / 0 change it. Either way the picture is marked checked.
TABS.checks = {
  key: (c) => `${c.doc}#${c.idx}`,
  async enter() {
    S.summary = S.summary || (await api("/api/summary"));
    S.checks = await api("/api/checks");
    const f = S.filters.checks;
    if (!S.checks.some((l) => l.id === f.list)) f.list = S.checks[0]?.id ?? "";
    renderFilters([
      { key: "list", label: "List", options: S.checks.map((l) => [l.id, `${l.title} (${l.items.length})`]) },
      { key: "status", label: "Status", options: [["unchecked", "Unchecked"], ["checked", "Checked"], ["all", "All"]] },
    ]);
    refreshList();
  },
  current: () => S.checks.find((l) => l.id === S.filters.checks.list),
  filter() {
    const l = this.current();
    const st = S.filters.checks.status;
    return l ? l.items.filter((c) => st === "all" || (st === "checked") === c.checked) : [];
  },
  count(n) {
    const l = this.current();
    if (!l) return "No lists yet";
    const done = l.items.filter((c) => c.checked).length;
    return `${n} shown · ${done}/${l.items.length} checked${l.missing ? ` · ${l.missing} not found in the data` : ""}`;
  },
  empty() {
    const l = this.current();
    $("detail-pane").innerHTML = l
      ? `<h2>${esc(l.title)}</h2><p>${esc(l.description)}</p><p class="hint">Nothing here with these filters.</p>`
      : `<p class="hint">No checklists. Make them with <code>python scripts/make_checklists.py</code>; they go in <code>03_manual_refined/checks/</code>.</p>`;
    $("overlay").innerHTML = "";
  },
  row(c) {
    const lab = c.furniture ? FURN_LABEL[c.furniture] : "undecided";
    const done = c.checked ? ` <span class="badge done">checked</span>` : "";
    return `<img loading="lazy" src="${thumb(c.doc, c.idx)}"><div class="meta"><div>${esc(shortDoc(c.doc))}</div>
      <div class="sub">p. ${c.page} · ${c.kind ? `${esc(c.kind)} · ` : ""}label: ${esc(lab)}${done}</div></div>`;
  },
  async detail(c, seq) {
    const d = await getDoc(c.doc);
    const pic = d.pictures[c.idx];
    const l = this.current();
    if (stale(seq)) return; // you moved on while this was loading
    $("detail-pane").innerHTML = `<div class="sub">${esc(l.title)}</div>
      <h2>${esc(shortDoc(c.doc))} · p. ${c.page}</h2>
      <div class="sub">${esc(pic.ref)} · ${pic.img_w}×${pic.img_h}px · ${(pic.area_frac * 100).toFixed(1)}% of page${c.checked ? ' · <span class="badge done">checked</span>' : ""}</div>
      <img class="big-thumb" src="${thumb(c.doc, c.idx)}">
      ${c.kind ? `<div class="hint" style="margin-top:8px">${esc(c.kind)}</div>` : ""}
      <div class="caption-box">${esc(c.why || "")}</div>
      <div class="hint">Your label: <b>${esc(c.furniture ? FURN_LABEL[c.furniture] : "undecided")}</b></div>
      <div class="actions"><button id="chk-ok" class="active"><kbd>y</kbd>Label is right</button></div>
      <div class="actions"><span class="hint">Change label:</span>${FURNITURE.map((x) => `<button data-f="${x.value}" class="${c.furniture === x.value ? "default" : ""}"><kbd>${x.key}</kbd>${x.label}</button>`).join("")}</div>
      ${noteBox(c, d)}`;
    $("chk-ok").onclick = () => this.decide(c, null);
    for (const b of $("detail-pane").querySelectorAll("button[data-f]")) b.onclick = () => this.decide(c, b.dataset.f);
    bindNote(c, d);
    S.shown = c;
    showPdf(c.doc, c.page, pictureOverlay(c.doc, c.idx, figureCaptions(d, c.idx)));
  },
  // value null = keep the label. A new label pulls the picture out of its group, as in the other tabs.
  decide(c, value) {
    if (!c || shownItem() !== c) return false;
    const fields = value && value !== c.furniture
      ? { furniture: value, furniture_source: "single", ungrouped: true, label_checked: true }
      : { label_checked: true };
    const pos = S.sel;
    return decideAction(async () => {
      const d = await getDoc(c.doc);
      const r = await api("/api/picture", { doc: c.doc, idx: c.idx, fields });
      setEntry(c.doc, d.pictures[c.idx].ref, r.entry);
      S.checks = await api("/api/checks");
      advance(this, c, pos);
    });
  },
  key_(e) {
    const c = shownItem();
    if (!c) return false;
    if (e.key === "y") { this.decide(c, null); return true; }
    const fu = FURNITURE.find((x) => x.key === e.key);
    if (fu) { this.decide(c, fu.value); return true; }
    if (e.key === "n") { $("note").focus(); return true; }
    return false;
  },
};

// ---------- tab: data tables ----------
// Table merging review: is table B (top of page p + 1) the continuation of table A (end of page p)?
// Decisions are saved in 03_manual_refined/tables/<doc>.json, the table-merging benchmark's ground truth.
const pairKey = (p) => `${p.doc}#${p.i}`;
const yesNo = (m) => (m === true ? "merge" : m === false ? "separate" : "undecided");

function tableRows(rows) {
  if (!rows || !rows.length) return `<div class="hint">no cells</div>`;
  return `<table class="cells">${rows.map((r) => `<tr>${r.map((c) => `<td>${esc(c)}</td>`).join("")}</tr>`).join("")}</table>`;
}

TABS.tables = {
  pairs: [],
  current: null, // detail of the pair on screen
  async enter() {
    this.pairs = await api("/api/tables");
    S.filters.tables ||= { split: "all", status: "undecided", suggestion: "any", doc: "" };
    const docs = [...new Set(this.pairs.map((p) => p.doc))];
    renderFilters([
      { key: "split", label: "Split", options: [["all", "All"], ["dev", "Dev"], ["test", "Test"]] },
      { key: "status", label: "Status", options: [["undecided", "To review (flagged)"], ["hold", "On hold"], ["manual", "Decided by you"], ["auto", "Auto-decided"], ["toc", "Table of contents"], ["merge", "Merge"], ["separate", "Separate"], ["all", "All"]] },
      { key: "suggestion", label: "Suggestion", options: [["any", "Any"], ["merge", "Merge"], ["separate", "Separate"], ["unsure", "Unsure"], ["disagree", "Disagrees with you"]] },
      { key: "doc", label: "Document", options: [["", "All docs"], ...docs.map((d) => [d, shortDoc(d)])] },
    ]);
    refreshList();
  },
  key: pairKey,
  filter() {
    const f = S.filters.tables;
    return this.pairs.filter((p) => {
      if (f.split !== "all" && p.split !== f.split) return false;
      if (f.doc && p.doc !== f.doc) return false;
      const decided = typeof p.merge === "boolean";
      if (f.status === "undecided" && (decided || p.hold)) return false;
      if (f.status === "hold" && !p.hold) return false;
      if (f.status === "manual" && p.source !== "manual") return false;
      if (f.status === "auto" && p.source !== "auto") return false;
      if (f.status === "toc" && !p.toc) return false;
      if (f.status === "merge" && p.merge !== true) return false;
      if (f.status === "separate" && p.merge !== false) return false;
      const s = p.suggestion;
      if (f.suggestion === "merge" && !(s && s.merge)) return false;
      if (f.suggestion === "separate" && !(s && !s.merge)) return false;
      if (f.suggestion === "unsure" && !(s && !s.sure)) return false;
      if (f.suggestion === "disagree" && !(s && decided && s.merge !== p.merge)) return false;
      return true;
    });
  },
  count(n) {
    const done = this.pairs.filter((p) => typeof p.merge === "boolean").length;
    const auto = this.pairs.filter((p) => p.source === "auto").length;
    return `${n} shown · ${done}/${this.pairs.length} pairs decided (${auto} auto)`;
  },
  row(p) {
    const dec = typeof p.merge === "boolean" ? ` <span class="badge done">${yesNo(p.merge)}${p.source === "auto" ? " (auto)" : ""}</span>` : "";
    const s = p.suggestion ? ` · suggests ${yesNo(p.suggestion.merge)}${p.suggestion.sure ? "" : " (unsure)"}` : "";
    return `<div class="noimg">p. ${p.page_a}→${p.page_b}</div><div class="meta"><div>${esc(shortDoc(p.doc))}</div>
      <div class="sub">${esc(p.split)} · ${esc(p.a.replace("#/tables/", "t"))}→${esc(p.b.replace("#/tables/", "t"))}${esc(s)}${p.toc ? ' <span class="badge">contents</span>' : ""}${dec}</div></div>`;
  },
  empty() {
    $("detail-pane").innerHTML = `<p class="hint">Nothing here with these filters.</p>`;
    $("pair-pages").innerHTML = "";
  },
  async detail(p, seq) {
    const d = await api(`/api/table/${enc(p.doc)}/${p.i}`);
    if (stale(seq)) return;
    this.current = d;
    this.shift = 0;
    const s = d.suggestion;
    const tbl = (t, name) => `<h3>${name}: ${esc((name === "A" ? d.a : d.b))} · p. ${name === "A" ? d.page_a : d.page_b} · ${t.rows} rows × ${t.cols} cols</h3>
      ${t.caption ? `<div class="caption-box">${esc(t.caption)}</div>` : `<div class="caption-box none">no caption</div>`}`;
    $("detail-pane").innerHTML = `
      <h2>${esc(shortDoc(d.doc))} · p. ${d.page_a} → ${d.page_b}</h2>
      <div class="sub">${esc(p.split)} · decision: <b>${yesNo(d.merge)}</b>${d.source ? ` (${esc(d.source)})` : ""}</div>
      ${d.toc ? `<div class="hint">Both tables look like a table of contents / list of figures or tables.</div>` : ""}
      ${d.auto_why && d.source === "auto" ? `<div class="hint">Auto-decided: ${esc(d.auto_why)}</div>` : ""}
      ${d.flag && d.source !== "auto" ? `<div class="suggest flag">Flagged: ${esc(d.flag)}</div>` : ""}
      ${d.rule ? `<div class="suggest">Rule: <b>${d.rule.merge === null ? "unclear" : yesNo(d.rule.merge)}</b> <span class="hint">${esc(d.rule.why)}</span></div>` : ""}
      ${s ? `<div class="suggest">Suggestion: <b>${yesNo(s.merge)}</b>${s.sure ? "" : ' <span class="badge warn">unsure</span>'} <span class="hint">${esc(s.why || "")} (${esc(s.source || "")})</span></div>` : ""}
      <div class="actions">
        <button data-m="1" class="${d.merge === true ? "active" : ""}"><kbd>m</kbd>Merge (B continues A)</button>
        <button data-m="0" class="${d.merge === false ? "active" : ""}"><kbd>s</kbd>Separate</button>
        ${s ? `<button id="tb-accept"><kbd>y</kbd>Accept suggestion</button>` : ""}
      </div>
      ${tbl(d.A, "A")}
      <div class="hint">First rows</div>${tableRows(d.A.first)}
      ${d.A.last.length ? `<div class="hint">Last rows</div>${tableRows(d.A.last)}` : ""}
      <h3>Between A and B (body items)</h3>
      ${d.between.length ? d.between.map((b) => `<div class="item"><span class="lab">${esc(b.label)}</span><span class="txt">${esc(b.text)}</span></div>`).join("") : `<div class="hint">nothing</div>`}
      ${tbl(d.B, "B")}
      <div class="hint">First rows</div>${tableRows(d.B.first)}
      <label class="hint">Note<textarea id="tb-note">${esc(d.note || "")}</textarea></label>`;
    for (const b of $("detail-pane").querySelectorAll("button[data-m]")) b.onclick = () => this.decide(p, b.dataset.m === "1");
    if (s) $("tb-accept").onclick = () => this.decide(p, s.merge);
    const ta = $("tb-note");
    ta.onkeydown = (e) => { if (e.key === "Escape") ta.blur(); };
    ta.onchange = () => {
      const note = ta.value;
      enqueue(async () => {
        await api("/api/table", { doc: p.doc, i: p.i, fields: { note } });
        p.note = note;
      });
    };
    S.shown = p;
    this.redraw(true);
  },
  decide(p, merge) {
    if (!p || shownItem() !== p) return false;
    const pos = S.sel;
    return decideAction(async () => {
      await api("/api/table", { doc: p.doc, i: p.i, fields: { merge } });
      this.pairs = await api("/api/tables");
      advance(this, p, pos);
    });
  },
  // ◀ ▶ / [ ] move the two-page view around the pair for context; ↺ goes back to the pair's pages.
  shift: 0,
  async shiftBy(delta, reset = false) {
    const d = this.current;
    if (!d) return;
    const n = (await loadPdf(d.doc)).numPages;
    const s = reset ? 0 : this.shift + delta;
    if (d.page_a + s < 1 || d.page_b + s > n) return;
    this.shift = s;
    this.redraw(s === 0);
  },
  // Both pages stacked: A boxed in blue on page p, B in orange on page p + 1, other tables dashed.
  async redraw(scroll = false) {
    const d = this.current;
    if (!d || S.tab !== "tables") return;
    const seq = S.renderSeq;
    const pdf = await loadPdf(d.doc);
    const pa = d.page_a + this.shift, pb = d.page_b + this.shift;
    $("pg-label").textContent = `p. ${pa}–${pb} / ${pdf.numPages}` + (this.shift ? ` · pair ${d.page_a}–${d.page_b}` : "");
    $("pdf-doc").textContent = shortDoc(d.doc);
    $("pdf-doc").title = d.doc;
    const wrap = $("pair-pages");
    const avail = $("pdf-scroll").clientWidth - 20;
    const blocks = [];
    for (const page of [pa, pb]) {
      const pg = await pdf.getPage(page);
      if (seq !== S.renderSeq || this.current !== d) return;
      const base = pg.getViewport({ scale: 1 });
      const vp = pg.getViewport({ scale: (avail / base.width) * V.zoom });
      const dpr = window.devicePixelRatio || 1;
      const canvas = document.createElement("canvas");
      canvas.width = Math.floor(vp.width * dpr);
      canvas.height = Math.floor(vp.height * dpr);
      canvas.style.width = `${vp.width}px`;
      canvas.style.height = `${vp.height}px`;
      const block = document.createElement("div");
      block.className = "pair-page";
      block.style.width = `${vp.width}px`;
      block.appendChild(canvas);
      const ov = document.createElement("div");
      ov.className = "overlay";
      const [dw, dh] = d.pages[page] || [base.width, base.height];
      const sx = vp.width / dw, sy = vp.height / dh;
      const box = (bb, cls, label) => {
        const el = document.createElement("div");
        el.className = `box ${cls}`;
        Object.assign(el.style, { left: `${bb[0] * sx - 2}px`, top: `${bb[1] * sy - 2}px`, width: `${(bb[2] - bb[0]) * sx + 4}px`, height: `${(bb[3] - bb[1]) * sy + 4}px` });
        if (label) el.innerHTML = `<span class="tag">${label}</span>`;
        ov.appendChild(el);
      };
      for (const provs of Object.values(d.others)) for (const pr of provs) if (pr.page === page) box(pr.bbox, "otherpic");
      for (const pr of d.A.provs) if (pr.page === page) box(pr.bbox, "pic", "A");
      for (const pr of d.B.provs) if (pr.page === page) box(pr.bbox, "tabB", "B");
      block.appendChild(ov);
      const label = document.createElement("div");
      label.className = "sub";
      label.textContent = `page ${page}`;
      blocks.push(label, block);
      pg.render({ canvasContext: canvas.getContext("2d"), viewport: vp, transform: dpr !== 1 ? [dpr, 0, 0, dpr, 0, 0] : null }).promise.catch(() => {});
    }
    wrap.replaceChildren(...blocks);
    if (scroll) {
      // put the page break (bottom of A's page, top of B's page) in the middle of the view
      const sc = $("pdf-scroll");
      sc.scrollTop = blocks[1].offsetTop + blocks[1].offsetHeight - sc.clientHeight / 2;
    }
  },
  key_(e) {
    const p = shownItem();
    if (!p) return false;
    if (e.key === "m") { this.decide(p, true); return true; }
    if (e.key === "s") { this.decide(p, false); return true; }
    if (e.key === "y" && p.suggestion) { this.decide(p, p.suggestion.merge); return true; }
    if (e.key === "n") { $("tb-note").focus(); return true; }
    return false;
  },
};

// ---------- tab: cover pages ----------
// The first pages of each dev document, for building the logo keyword list (v1 plan, T1.0).
// Keywords and reviewed pages are saved in 03_manual_refined/logo_keywords.json.
const reEsc = (s) => s.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");

// Whole words, any case: "dated" doesn't match inside "Updated". Longest keywords are tried first.
function keywordRe(words) {
  const alts = words.filter(Boolean).sort((a, b) => b.length - a.length).map(reEsc);
  return alts.length ? new RegExp(`(?<![\\p{L}\\p{N}])(?:${alts.join("|")})(?![\\p{L}\\p{N}])`, "giu") : null;
}

function markKeywords(text, re) {
  if (!re) return esc(text);
  let out = "", last = 0;
  for (const m of text.matchAll(re)) {
    out += `${esc(text.slice(last, m.index))}<mark>${esc(m[0])}</mark>`;
    last = m.index + m[0].length;
  }
  return out + esc(text.slice(last));
}

TABS.covers = {
  key: (c) => `${c.doc}:${c.page}`,
  async enter() {
    S.covers = await api("/api/covers");
    renderFilters([
      { key: "pages", label: "Pages", options: [1, 2, 3, 5].filter((n) => n <= S.covers.max_pages).map((n) => [String(n), `First ${n}`]) },
      { key: "status", label: "Status", options: [["unreviewed", "Unreviewed"], ["reviewed", "Reviewed"], ["all", "All"]] },
    ]);
    this.renderKeywords();
    refreshList();
  },
  inRange: (c) => c.page <= +S.filters.covers.pages,
  filter() {
    const st = S.filters.covers.status;
    return S.covers.pages.filter((c) => this.inRange(c) && (st === "all" || (st === "reviewed") === c.reviewed));
  },
  count(n) {
    const all = S.covers.pages.filter(this.inRange);
    const done = all.filter((c) => c.reviewed).length;
    const scope = S.covers.split === "dev" ? "dev documents" : "all documents (no splits.json found)";
    return `${n} shown · ${done}/${all.length} pages reviewed · ${scope}`;
  },
  empty() {
    $("detail-pane").innerHTML = `<p class="hint">Nothing here with these filters.</p>`;
    $("overlay").innerHTML = "";
  },
  row(c) {
    const img = c.logos.length ? `<img loading="lazy" src="${thumb(c.doc, c.logos[0])}">` : `<div class="noimg">no logo</div>`;
    return `${img}<div class="meta"><div>${esc(shortDoc(c.doc))}</div>
      <div class="sub">p. ${c.page}/${c.n_pages} · ${plural(c.logos.length, "logo")}${c.reviewed ? ' <span class="badge done">reviewed</span>' : ""}</div></div>`;
  },
  async detail(c, seq) {
    const [data, d] = await Promise.all([api(`/api/page/${enc(c.doc)}/${c.page}`), getDoc(c.doc)]);
    if (stale(seq)) return; // you moved on while this was loading
    const re = keywordRe(S.covers.keywords);
    const picLabel = (idx) => {
      const p = data.pictures.find((x) => x.idx === idx);
      const f = p && p.entry.furniture;
      return f ? FURN_LABEL[f] : "undecided";
    };
    const rows = data.items.map((it) => {
      const pad = `padding-left:${8 + it.depth * 16}px`;
      if (it.idx != null) {
        const logo = c.logos.includes(it.idx);
        return `<div class="item${logo ? " sel" : ""}" style="${pad}"><span class="lab">${esc(it.label)}</span><span class="txt">#${it.idx} · ${esc(picLabel(it.idx))}</span></div>`;
      }
      const hit = re && it.text.search(re) >= 0;
      return `<div class="item wrap${it.layer === "furniture" ? " furn" : ""}${hit ? " cap" : ""}" style="${pad}" data-text="${esc(it.text)}" title="Click to copy into the keyword box">
        <span class="lab">${esc(it.label)}</span><span class="txt">${markKeywords(it.text, re)}</span></div>`;
    });
    $("detail-pane").innerHTML = `
      <h2>${esc(shortDoc(c.doc))} · p. ${c.page}/${c.n_pages}</h2>
      <div class="sub">${plural(c.logos.length, "picture")} labelled logo on this page (blue) · keyword matches in green</div>
      <div class="actions"><button id="cov-reviewed" class="${c.reviewed ? "" : "active"}"><kbd>y</kbd>${c.reviewed ? "Reviewed · mark not reviewed" : "Mark reviewed"}</button></div>
      <p class="hint">Click a text line to copy it into the keyword box, then trim it to the keyword and press Enter.</p>
      ${rows.join("") || `<p class="hint">Docling has no items on this page.</p>`}`;
    $("cov-reviewed").onclick = () => this.toggleReviewed();
    for (const r of $("detail-pane").querySelectorAll(".item[data-text]")) {
      r.onclick = () => {
        const box = $("kw-input");
        box.value = r.dataset.text;
        box.focus();
        box.select();
      };
    }
    S.shown = c;
    // PDF: logos in blue, other pictures dashed, text with a keyword in green (on any page you move to).
    showPdf(c.doc, c.page, (page, dd) => {
      const boxes = [];
      for (const p of dd.pictures) {
        if (p.page !== page) continue;
        const logo = (dd.annotations[p.ref] || {}).furniture === "logo";
        boxes.push({ bbox: p.bbox, cls: logo ? "pic" : "otherpic" });
      }
      if (re) for (const t of dd.texts) if (t.page === page && t.text.search(re) >= 0) boxes.push({ bbox: t.bbox, cls: "cap", title: t.text });
      return boxes;
    });
  },
  // The keyword list, under the page list.
  renderKeywords(focus = false) {
    const kws = S.covers.keywords;
    $("pic-controls").innerHTML = `<div class="hint">Logo keywords (${kws.length}) · whole words, any case</div>
      <input id="kw-input" type="text" placeholder="Type a keyword, Enter to add">
      ${kws.length
        ? kws.map((w, i) => `<div class="caption-box"><button data-i="${i}" title="Remove">✕</button>${esc(w)}</div>`).join("")
        : `<div class="caption-box none">No keywords yet</div>`}`;
    const box = $("kw-input");
    box.onkeydown = (e) => {
      if (e.key === "Enter") { e.preventDefault(); this.addKeyword(box.value); }
      if (e.key === "Escape") box.blur();
    };
    for (const b of $("pic-controls").querySelectorAll("button[data-i]")) {
      b.onclick = () => this.saveKeywords(kws.filter((_, i) => i !== +b.dataset.i));
    }
    if (focus) box.focus();
  },
  addKeyword(raw) {
    const w = raw.trim();
    if (!w) return;
    if (S.covers.keywords.some((k) => k.toLowerCase() === w.toLowerCase())) { toast(`"${w}" is already on the list`); return; }
    this.saveKeywords([...S.covers.keywords, w], true);
  },
  saveKeywords(keywords, focus = false) {
    enqueue(async () => {
      S.covers = await api("/api/covers", { keywords });
      this.renderKeywords(focus);
      const cur = S.list[S.sel];
      refreshList(cur ? this.key(cur) : null); // redraws the highlights
    });
  },
  toggleReviewed() {
    const c = shownItem();
    if (!c) return;
    const pos = S.sel;
    decideAction(async () => {
      S.covers = await api("/api/covers", { doc: c.doc, page: c.page, reviewed: !c.reviewed });
      if (!c.reviewed) advance(this, c, pos); // just marked reviewed: go to the next page
      else refreshList(this.key(c));
    });
  },
  key_(e) {
    if (e.key === "y") { this.toggleReviewed(); return true; }
    return false;
  },
};

// ---------- tab: by document ----------
// One document, one page at a time: PDF page | pictures on the page | Docling items on the page.
// 02 is the starting point: a picture with no saved decision is shown with 02's layer and captions.
const BY_MEMORY = "review.bydoc"; // which document and page you were on, per browser
function byRecall() {
  try { return JSON.parse(localStorage.getItem(BY_MEMORY)) || {}; } catch { return {}; }
}
function byRemember() {
  try { localStorage.setItem(BY_MEMORY, JSON.stringify({ doc: S.by.doc, pages: S.by.pages })); } catch { /* no storage: start at page 1 next time */ }
}

const isFigure = (p) => p.layer === "body"; // as it stands now: the saved decision, or 02's answer
const needsFix = (p) => ["incorrect", "missing"].includes(p.entry.caption_verdict) && !p.entry.fixed;
const isDone = (p) => p.decided && !needsFix(p);
const plural = (n, word) => `${n} ${word}${n === 1 ? "" : "s"}`;

function byDecision(p) {
  const e = p.entry;
  if (!e.furniture) return `<span class="badge">02 default: ${p.layer02 === "furniture" ? "furniture" : "figure"}</span>`;
  if (e.furniture !== "none") return `<span class="badge done">${esc(FURN_LABEL[e.furniture])}</span>`;
  if (!e.caption_verdict) return `<span class="badge warn">Figure · caption not checked</span>`;
  return `<span class="badge ${e.fixed ? "done" : VERDICT_BADGE[e.caption_verdict]}">Figure · ${esc(e.caption_verdict)}${e.fixed ? " · fixed" : ""}</span>`;
}

const byGroup = (p) => (p.group ? `same as ${plural(p.group.others, "other")} in group ${esc(p.group.id)}` : "");

TABS.bydoc = {
  key: figKey,
  count: (n) => (n ? `${plural(n, "picture")} on this page` : ""),

  async enter() {
    S.summary = await api("/api/summary");
    $("filters").innerHTML = "";
    if (!S.summary.docs.length) return;
    if (!S.by.doc) {
      const mem = byRecall();
      S.by.pages = mem.pages || {};
      S.by.doc = S.summary.docs.some((d) => d.doc === mem.doc) ? mem.doc : S.summary.docs[0].doc;
    }
    await this.show(S.by.doc, S.by.pages[S.by.doc] || 1);
  },

  // The loaded page, or null while the page you asked for is still loading.
  current() {
    const data = S.by.data;
    return data && data.doc === S.by.doc && data.page === S.by.page ? data : null;
  },

  filter() {
    const data = this.current();
    return data ? data.pictures : [];
  },

  row(p) {
    const group = byGroup(p);
    return `<img loading="lazy" src="${thumb(p.doc, p.idx)}"><div class="meta"><div>#${p.idx} · 02: ${esc(p.layer02)}</div>
      <div>${byDecision(p)}</div>${group ? `<div class="sub" title="${group}">${group}</div>` : ""}</div>`;
  },

  // Go to a page of a document. Until it has loaded, no key acts on the page that is still on screen.
  show(doc, page, keepKey = null) {
    const info = S.summary.docs.find((d) => d.doc === doc);
    if (!info) return Promise.resolve();
    S.by.doc = doc;
    S.by.page = Math.min(info.pages, Math.max(1, Math.round(page) || 1));
    S.by.pages[doc] = S.by.page;
    byRemember();
    S.shown = null;
    S.renderSeq++;
    S.fixFor = null;
    S.by.pdfFor = null;
    this.renderBar();
    return this.reload(keepKey);
  },

  // Back goes one page. Next skips to the next page that still has an undecided picture.
  turn(delta) {
    const info = S.summary && S.summary.docs.find((d) => d.doc === S.by.doc);
    if (!info) return;
    let next = Math.min(info.pages, Math.max(1, S.by.page + delta));
    if (delta > 0) {
      const data = this.current();
      if (!data) return; // still loading: the next press decides from the page you see
      if (data.next_undecided == null) { toast("No undecided pictures after this page."); return; }
      next = data.next_undecided;
    }
    if (next !== S.by.page) this.show(S.by.doc, next).catch((err) => toast(err.message));
  },

  // Fetches the page again. keepKey keeps that picture selected; with advance, a picture that is
  // now finished hands over to the next unfinished one on the page.
  async reload(keepKey = null, advance = false) {
    const { doc, page } = S.by;
    const seq = ++S.by.loadSeq;
    const [data] = await Promise.all([api(`/api/page/${enc(doc)}/${page}`), getDoc(doc)]);
    if (seq !== S.by.loadSeq || S.tab !== "bydoc") return; // a newer load (or another tab) took over
    const turned = !S.by.data || S.by.data.doc !== doc || S.by.data.page !== page;
    S.by.data = data;
    const pics = data.pictures;
    let i = keepKey ? pics.findIndex((p) => figKey(p) === keepKey) : -1;
    if (i >= 0 && advance && isDone(pics[i])) {
      const next = pics.map((_, k) => (i + 1 + k) % pics.length).find((k) => !isDone(pics[k]));
      if (next !== undefined) i = next;
    }
    if (i < 0) i = turned ? Math.max(0, pics.findIndex((p) => !isDone(p))) : S.sel;
    S.sel = i;
    this.renderBar();
    refreshList();
  },

  renderBar() {
    const docs = S.summary ? S.summary.docs : [];
    const picker = $("by-doc");
    if (document.activeElement !== picker) {
      picker.innerHTML = docs.map((d) => {
        const done = d.pages_checked === d.pic_pages;
        return `<option value="${esc(d.doc)}"${d.doc === S.by.doc ? " selected" : ""}>${done ? "✓ " : ""}${esc(shortDoc(d.doc))} · ${d.pages_checked}/${d.pic_pages} pages</option>`;
      }).join("");
    }
    const info = docs.find((d) => d.doc === S.by.doc);
    const nPages = info ? info.pages : 1;
    if (document.activeElement !== $("by-page")) $("by-page").value = S.by.page;
    $("by-page").max = nPages;
    $("by-pages").textContent = nPages;
    $("by-prev").disabled = S.by.page <= 1;

    const data = this.current();
    $("by-next").disabled = !!data && data.next_undecided == null;
    const status = $("by-status");
    const n = data ? data.pictures.length : 0;
    const decided = data ? data.pictures.filter((p) => p.decided).length : 0;
    status.className = `badge${!data || !n ? "" : data.checked ? " done" : " warn"}`;
    status.textContent = !data ? "loading…" : !n ? "no pictures on this page" : data.checked ? "✓ page checked" : `${decided} of ${plural(n, "picture")} decided`;
    $("by-accept").disabled = !data || !data.pictures.some((p) => p.accept);
    const prog = data ? data.progress : info;
    $("by-progress").textContent = prog ? `${prog.pages_checked} of ${plural(prog.pic_pages, "page")} with pictures checked` : "";
  },

  // The Docling items of this page, in reading order. The selected picture and the captions
  // currently chosen for it are highlighted; furniture is greyed.
  renderBody(p, captions) {
    const data = this.current();
    if (!data) return;
    const pane = $("detail-pane");
    const pageKey = `${data.doc}:${data.page}`;
    const top = S.by.bodyFor === pageKey ? pane.scrollTop : 0;
    const rows = data.items.map((it) => {
      const isPic = it.idx != null;
      const cls = ["item", it.layer === "furniture" ? "furn" : "", isPic ? "pick" : "", isPic && p && it.idx === p.idx ? "sel" : "", captions.includes(it.ref) ? "cap" : ""].filter(Boolean).join(" ");
      return `<div class="${cls}" style="padding-left:${8 + it.depth * 16}px"${isPic ? ` data-idx="${it.idx}"` : ""} title="${esc(it.text)}">
        <span class="lab">${esc(it.label)}</span>${it.layer === "furniture" ? '<span class="lab">furniture</span>' : ""}<span class="txt">${isPic ? `#${it.idx}` : esc(it.text)}</span></div>`;
    });
    pane.innerHTML = `<div id="body-head"><h2>Docling body · page ${data.page}</h2><div class="sub">${plural(data.items.length, "item")} in reading order · grey = furniture</div></div>
      ${rows.join("") || `<p class="hint" style="padding:10px">Docling has no items on this page.</p>`}`;
    for (const r of pane.querySelectorAll(".item.pick")) {
      r.onclick = () => select(S.list.findIndex((x) => x.idx === +r.dataset.idx));
    }
    pane.scrollTop = top;
    const selKey = p ? figKey(p) : null;
    if (S.by.bodySel !== selKey || S.by.bodyFor !== pageKey) {
      const row = pane.querySelector(".item.sel");
      if (row) row.scrollIntoView({ block: "nearest" });
    }
    S.by.bodyFor = pageKey;
    S.by.bodySel = selKey;
  },

  // A page with no pictures: nothing to decide, but the PDF and the Docling items are still shown.
  empty() {
    const data = this.current();
    $("overlay").innerHTML = "";
    if (!data) { $("pic-controls").innerHTML = ""; return; }
    $("pic-controls").innerHTML = `<p class="hint">Docling extracted no pictures from this page.</p>`;
    this.renderBody(null, []);
    S.by.pdfFor = null;
    showPdf(data.doc, data.page, () => []);
  },

  async detail(p, seq) {
    const d = await getDoc(p.doc);
    if (stale(seq) || !this.current() || p.doc !== S.by.doc || p.page !== S.by.page) return;
    const key = figKey(p);
    // The working caption selection belongs to one picture and starts from its current captions.
    if (S.fixFor !== key) {
      S.fixFor = key;
      S.fixCaptions = [...p.captions];
      S.fixText = savedText(p.entry);
    }
    const sel = S.fixCaptions;
    const e = p.entry;
    const changed = this.captionChanged(p);
    const differs02 = JSON.stringify(sel) !== JSON.stringify(p.captions02);
    const figure = isFigure(p);
    const furnBtn = (f) => {
      const is02 = !e.furniture && f.value === "none" && p.layer02 !== "furniture";
      return `<button data-f="${f.value}" class="${e.furniture === f.value ? "active" : is02 ? "default" : ""}"${is02 ? ' title="02\'s answer, not saved yet"' : ""}><kbd>${f.key}</kbd>${f.label}</button>`;
    };
    const verdictBtn = (k, v, label) => `<button data-v="${v}" class="${e.caption_verdict === v ? "active" : ""}"><kbd>${k}</kbd>${label}</button>`;
    const capBox = (r) => `<div class="caption-box"><button data-rm="${esc(r)}">✕</button>${esc(d.textByRef[r]?.text ?? r)}
      <div class="sub">p. ${d.textByRef[r]?.page ?? "?"} · ${esc(d.textByRef[r]?.label ?? "")}</div></div>`;
    const state = e.furniture
      ? `Saved: <b>${esc(FURN_LABEL[e.furniture])}</b>${e.caption_verdict ? ` · caption <b>${esc(e.caption_verdict)}</b>${e.fixed ? " (fixed)" : ""}` : ""}`
      : p.layer02 === "furniture"
        ? `Not saved yet. 02 says <b>furniture</b> but gives no category: pick one (<kbd>1</kbd>–<kbd>4</kbd>)${p.group && p.group.decision && p.group.decision !== "none" ? `, or <kbd>a</kbd> to take the group's (${esc(FURN_LABEL[p.group.decision])})` : ""}.`
        : `Not saved yet. Showing 02: <b>figure</b>, ${p.captions02.length ? "with this caption" : "no caption"}.`;
    $("pic-controls").innerHTML = `
      <div class="sub">#${p.idx} · ${esc(p.ref)} · ${p.img_w}×${p.img_h}px · ${(p.area_frac * 100).toFixed(1)}% of page</div>
      <img class="big-thumb" src="${thumb(p.doc, p.idx)}">
      <div>${state}</div>
      <div class="actions">${FURNITURE.map(furnBtn).join("")}</div>
      ${p.group ? `<div class="actions"><span class="hint">${byGroup(p)}${p.group.decision ? ` (group: ${esc(FURN_LABEL[p.group.decision])})` : ""}</span>
        <button id="by-group"${e.furniture ? "" : " disabled"} title="Give every picture in the group this picture's furniture decision"><kbd>g</kbd>Apply to group</button></div>` : ""}
      ${figure ? `
        <div class="hint">Caption${changed ? " · <span class=\"warn-text\">changed, not saved</span>" : e.fixed ? " · fixed" : " · from 02"}. Click text boxes on the PDF to add or remove.</div>
        ${sel.length ? sel.map(capBox).join("") : `<div class="caption-box none">No caption</div>`}
        ${typedCaptionBox()}
        <div class="actions">${p.has_caption
          ? verdictBtn("c", "correct", "Caption correct") + verdictBtn("x", "incorrect", "Caption incorrect")
          : verdictBtn("i", "intended", "No caption is right") + verdictBtn("m", "missing", "Caption missing")}
          <button id="by-save"${changed ? ' class="active"' : " disabled"}><kbd>⏎</kbd>Save caption</button>
          ${differs02 ? `<button id="by-reset">Reset to 02</button>` : ""}</div>`
        : `<div class="hint">Furniture: its caption is not reviewed. Press <kbd>0</kbd> if this is a real figure.</div>`}
      ${noteBox(p, d)}`;
    const pc = $("pic-controls");
    for (const b of pc.querySelectorAll("button[data-f]")) b.onclick = () => this.furniture(b.dataset.f);
    for (const b of pc.querySelectorAll("button[data-v]")) b.onclick = () => this.verdict(b.dataset.v);
    for (const b of pc.querySelectorAll("button[data-rm]")) b.onclick = () => this.toggle(b.dataset.rm);
    if ($("by-group")) $("by-group").onclick = () => this.group();
    if ($("by-save")) $("by-save").onclick = () => this.saveCaption();
    if ($("by-reset")) $("by-reset").onclick = () => { S.fixCaptions = [...p.captions02]; S.fixText = ""; showSelected(); };
    if ($("typed-cap")) {
      bindTypedCaption(() => {
        const b = $("by-save"), on = this.captionChanged(p);
        b.disabled = !on; b.classList.toggle("active", on);
      }, () => this.saveCaption());
    }
    bindNote(p, d);
    this.renderBody(p, sel);
    S.shown = p;

    // The PDF follows the selected picture. While it stays selected, a page you moved to with the
    // toolbar ◀ ▶ (a caption on another page) is kept.
    const same = S.by.pdfFor === key && V.doc === p.doc;
    S.by.pdfFor = key;
    V.doc = p.doc; V.itemPage = p.page; V.page = same ? V.page : p.page;
    V.overlay = pictureOverlay(p.doc, p.idx, sel, { clickableTexts: true });
    V.onTextClick = (ref) => this.toggle(ref);
    renderPage(!same);
  },

  toggle(ref) {
    const p = shownItem();
    if (!p || S.fixFor !== figKey(p)) return;
    if (!isFigure(p)) { toast("This is furniture. Press 0 first if it is a real figure."); return; }
    const i = S.fixCaptions.indexOf(ref);
    if (i >= 0) S.fixCaptions.splice(i, 1); else S.fixCaptions.push(ref);
    showSelected();
  },

  // One decision on the picture on screen (ignored while it is loading or another save is running).
  decide(p, fields) {
    if (!p || shownItem() !== p) return false;
    return decideAction(async () => {
      const r = await api("/api/picture", { doc: p.doc, idx: p.idx, fields });
      setEntry(p.doc, p.ref, r.entry);
      await this.reload(figKey(p), true);
      updateStats();
    });
  },

  // Deciding here never touches the rest of the picture's group (that is what g is for).
  furniture(value) {
    const p = shownItem();
    if (p) this.decide(p, { furniture: value, furniture_source: "single" });
  },

  // A caption decision on a picture whose "figure" is still only 02's answer saves that too.
  asFigure: (p) => (p.entry.furniture ? {} : { furniture: "none", furniture_source: "single" }),

  verdict(value) {
    const p = shownItem();
    if (!p) return;
    if (!isFigure(p)) { toast("This is furniture. Press 0 first if it is a real figure."); return; }
    if (!(p.has_caption ? ["correct", "incorrect"] : ["intended", "missing"]).includes(value)) {
      toast(p.has_caption ? "This picture has a caption: c correct, x incorrect." : "This picture has no caption: i intended, m missing.");
      return;
    }
    this.decide(p, { caption_verdict: value, ...this.asFigure(p) });
  },

  captionChanged(p) {
    return JSON.stringify(S.fixCaptions) !== JSON.stringify(p.captions) || S.fixText.trim() !== savedText(p.entry);
  },

  saveCaption() {
    const p = shownItem();
    if (!p || S.fixFor !== figKey(p)) return;
    if (!isFigure(p)) { toast("This is furniture. Press 0 first if it is a real figure."); return; }
    if (!this.captionChanged(p)) { toast("Caption not changed. Click text boxes on the PDF or type a caption first."); return; }
    const fields = { captions: [...S.fixCaptions], caption_text: S.fixText.trim() || null, fixed: true, ...this.asFigure(p) };
    // A fix means 02's caption was wrong (or missing), so the verdict says so.
    if (!["incorrect", "missing"].includes(p.entry.caption_verdict)) fields.caption_verdict = p.captions02.length ? "incorrect" : "missing";
    if (this.decide(p, fields)) S.fixFor = null;
  },

  accept() {
    const data = this.current();
    if (!data) return;
    const keep = S.list[S.sel] ? figKey(S.list[S.sel]) : null;
    decideAction(async () => {
      const r = await api("/api/accept_page", { doc: data.doc, page: data.page });
      for (const [ref, entry] of Object.entries(r.entries)) setEntry(data.doc, ref, entry);
      const left = r.skipped ? ` ${plural(r.skipped, "picture")} still to decide (02 furniture has no category: 1–4).` : "";
      toast(r.count ? `Accepted 02 for ${plural(r.count, "picture")}.${left}` : `Nothing to accept on this page.${left}`);
      await this.reload(keep, true);
      updateStats();
    });
  },

  group() {
    const p = shownItem();
    if (!p) return;
    if (!p.group) { toast("This picture is not in a group."); return; }
    const value = p.entry.furniture;
    if (!value) { toast("Decide this picture first (0–4), then press g."); return; }
    decideAction(async () => {
      await api("/api/group_decide", { group: p.group.id, furniture: value });
      S.docs.clear(); // members can be in any document
      toast(`${FURN_LABEL[value]}: applied to all ${p.group.others + 1} pictures in group ${p.group.id}`);
      await this.reload(figKey(p), true);
      updateStats();
    });
  },

  key_(e) {
    const f = FURNITURE.find((x) => x.key === e.key);
    if (f) { this.furniture(f.value); return true; }
    const v = { c: "correct", x: "incorrect", i: "intended", m: "missing" }[e.key];
    if (v) { this.verdict(v); return true; }
    switch (e.key) {
      case "Enter": this.saveCaption(); return true;
      case "a": this.accept(); return true;
      case "g": this.group(); return true;
      case "n": if ($("note")) $("note").focus(); return true;
    }
    return false;
  },
};

$("by-doc").onchange = (e) => { e.target.blur(); TABS.bydoc.show(e.target.value, S.by.pages[e.target.value] || 1).catch((err) => toast(err.message)); };
$("by-page").onchange = (e) => { e.target.blur(); TABS.bydoc.show(S.by.doc, +e.target.value).catch((err) => toast(err.message)); };
$("by-page").onkeydown = (e) => { if (e.key === "Escape") { e.target.value = S.by.page; e.target.blur(); } };
$("by-prev").onclick = () => TABS.bydoc.turn(-1);
$("by-next").onclick = () => TABS.bydoc.turn(1);
$("by-accept").onclick = () => TABS.bydoc.accept();

// ---------- undo ----------
let toastTimer;
function toast(msg) {
  const t = $("toast");
  t.textContent = msg;
  t.hidden = false;
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => { t.hidden = true; }, 2500);
}

// Each z joins the same queue as saves, so it runs after any change you made before it,
// and each press undoes exactly one step. If an undo fails (or there's nothing left),
// the presses still waiting are dropped rather than firing later.
let undoGen = 0;
function undo() {
  const gen = undoGen;
  enqueue(async () => {
    if (gen !== undoGen) return;
    try {
      await undoOne();
    } catch (err) {
      undoGen++;
      throw err;
    }
  });
}

async function undoOne() {
  {
    const { undone } = await api("/api/undo", {});
    if (!undone) { undoGen++; toast("Nothing to undo"); return; }
    if (undone.kind === "table") {
      if (S.tab === "tables") {
        TABS.tables.pairs = await api("/api/tables");
        const [doc, i] = undone.focus;
        refreshList(`${doc}#${i}`);
      }
      updateStats();
      toast(`Undid: ${undone.label}${undone.remaining ? ` (${undone.remaining} more)` : ""}`);
      return;
    }
    for (const doc of undone.docs) S.docs.delete(doc); // drop stale annotations
    const [doc, idx] = undone.focus;
    S.member = 0;
    S.fixFor = null;
    if (S.tab === "bydoc") {
      // Stay on this page if the undone change touched it (a group decision reaches many pages);
      // otherwise go to where the change was.
      const here = TABS.bydoc.current();
      const hit = here && here.pictures.find((p) => undone.refs.some(([d, r]) => d === p.doc && r === p.ref));
      if (hit) {
        await TABS.bydoc.reload(figKey(hit));
      } else {
        const d = await getDoc(doc);
        await TABS.bydoc.show(doc, d.pictures[idx].page, `${doc}#${idx}`);
      }
    } else if (S.tab === "furniture") {
      S.groups = await api("/api/groups");
      const g = S.groups.find((x) => x.members.some(([d, i]) => d === doc && i === idx));
      refreshList(g ? g.id : null);
    } else if (S.tab === "checks") {
      S.checks = await api("/api/checks");
      refreshList(`${doc}#${idx}`);
    } else if (S.tab === "covers") {
      // z undoes label changes only (not keyword edits); a label change can change a page's logos.
      S.covers = await api("/api/covers");
      const cur = S.list[S.sel];
      refreshList(cur ? TABS.covers.key(cur) : null);
    } else {
      S.figures = await api("/api/figures");
      refreshList(`${doc}#${idx}`);
    }
    updateStats();
    toast(`Undid: ${undone.label}${undone.remaining ? ` (${undone.remaining} more)` : ""}`);
  }
}

// ---------- keyboard ----------
document.addEventListener("keydown", (e) => {
  if (e.target.closest("textarea, input, select") || e.metaKey || e.ctrlKey || e.altKey) return;
  if ($("help").open) return;
  // Holding a key down must not repeat a decision or an undo; only navigation may repeat.
  if (e.repeat && !["j", "k", "ArrowDown", "ArrowUp", "[", "]"].includes(e.key)) { e.preventDefault(); return; }
  let handled = true;
  switch (e.key) {
    case "j": case "ArrowDown": select(S.sel + 1); break;
    case "k": case "ArrowUp": select(S.sel - 1); break;
    case "[": if (S.tab === "bydoc") TABS.bydoc.turn(-1); else gotoPage(-1); break;
    case "]": if (S.tab === "bydoc") TABS.bydoc.turn(1); else gotoPage(1); break;
    case "b": $("pg-back").click(); break;
    case "=": case "+": $("zoom-in").click(); break;
    case "-": $("zoom-out").click(); break;
    case "?": $("help").showModal(); break;
    case "z": undo(); break;
    default: handled = TABS[S.tab].key_(e);
  }
  if (handled) e.preventDefault();
});
$("help-btn").onclick = () => $("help").showModal();

// ---------- stats ----------
async function updateStats() {
  S.summary = await api("/api/summary");
  const t = S.summary.docs.reduce((a, d) => {
    for (const k of ["pictures", "furniture_decided", "figures", "captions_checked", "to_fix"]) a[k] = (a[k] || 0) + d[k];
    return a;
  }, {});
  if (S.tab === "bydoc") TABS.bydoc.renderBar();
  const tb = S.summary.tables;
  $("stats").textContent = S.summary.tables_only
    ? `table pairs decided ${tb.decided}/${tb.pairs}`
    : `furniture decided ${t.furniture_decided}/${t.pictures} · captions checked ${t.captions_checked}/${t.figures} figures · to fix ${t.to_fix} · table pairs ${tb.decided}/${tb.pairs}`;
}

(async () => {
  await updateStats();
  if (S.summary.tables_only) {
    for (const b of document.querySelectorAll("#tabs button")) b.hidden = b.dataset.tab !== "tables";
    document.querySelector(".title").textContent = "Table review";
    document.title = "Table Review";
    setTab("tables");
  } else {
    setTab("furniture");
  }
})();
