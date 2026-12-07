// Bounding Box Editor (kludge): draw layout boxes inside the node, on the classic canvas too.
// This pack's own code (MIT), written from scratch with the ComfyUI frontend's public extension API
// (app.registerExtension, getCustomWidgets, node.addDOMWidget, nodeCreated, onExecuted, api.apiURL) and the canvas 2D API.
// The widget's value is the box JSON that bbox_editor.py reads (core Create Bounding Boxes' editor_state list plus
// the canvas size); this file only edits and previews it.

import { app } from "../../scripts/app.js";
import { api } from "../../scripts/api.js";

const NODE = "KludgeBoundingBoxEditor";
const WIDGET_TYPE = "KLUDGE_BBOXES";
const UNDO_LIMIT = 100;
const HANDLE = 5; // half size of a resize handle, screen px
const MIN_NEW = 4; // a drag shorter than this (screen px) does not make a box
const LINE = 15; // line height of the list's text fields, px
const MAX_LINES = 8; // an open field grows to this many lines, then scrolls
// Editor colors per box number (the preview output keeps core's colors: the palette's first color or grey).
const HUES = [205, 25, 120, 290, 55, 340, 170, 260, 0, 90];
const boxColor = (i, a = 1) => `hsla(${HUES[i % HUES.length]}, 85%, 60%, ${a})`;
const tag = (i) => String(i + 1).padStart(2, "0");

function el(tag, props = {}, style = {}) {
  const e = document.createElement(tag);
  Object.assign(e, props);
  Object.assign(e.style, style);
  return e;
}

// Python's round() (half to even), so Resolution Selector's size comes out as the node computes it.
const pyRound = (v) => {
  const f = Math.floor(v), d = v - f;
  return d > 0.5 ? f + 1 : d < 0.5 ? f : (f % 2 === 0 ? f : f + 1);
};
// comfy_extras/nodes_resolution.py ResolutionSelector.execute; the ratio is the "W:H" at the start of the option.
function resolutionSelector(node, slot) {
  const get = (n) => node.widgets?.find((w) => w.name === n)?.value;
  const m = /^(\d+):(\d+)/.exec(String(get("aspect_ratio") ?? ""));
  const mp = Number(get("megapixels")), mult = Number(get("multiple")) || 8;
  if (!m || !mp) return null;
  const [wr, hr] = [Number(m[1]), Number(m[2])];
  const scale = Math.sqrt((mp * 1024 * 1024) / (wr * hr));
  return pyRound(((slot === 0 ? wr : hr) * scale) / mult) * mult;
}

// The frontend redraws the graph canvas on its own when a widget changes, so poll() from onDrawForeground sees a new
// Resolution Selector ratio right away; a value set from a script shows on the next redraw.
// When the input `name` is linked: {value, from} (value null when it cannot be read before a run); else null.
function linkedValue(node, name) {
  const input = node.inputs?.find((i) => i.name === name);
  const graph = node.graph;
  if (input?.link == null || !graph) return null;
  let link = graph.getLink?.(input.link) ?? graph.links?.[input.link];
  for (let hop = 0; link && hop < 16; hop++) {
    const src = graph.getNodeById(link.origin_id);
    if (!src) break;
    const type = src.comfyClass || src.type;
    if (type === "Reroute") { // the old Reroute node passes its input through
      const id = src.inputs?.[0]?.link;
      link = id == null ? null : graph.getLink?.(id) ?? graph.links?.[id];
      continue;
    }
    const from = src.title || type;
    let value = null;
    if (type === "ResolutionSelector") value = resolutionSelector(src, link.origin_slot);
    else if (type === "PrimitiveNode") value = src.widgets?.[0]?.value;
    else {
      // Int / PrimitiveInt style nodes: one widget named "value" or named like the output
      const outName = src.outputs?.[link.origin_slot]?.name;
      const w = src.widgets?.find((x) => x.name === "value" || x.name === outName);
      if (w && src.outputs?.length === 1) value = w.value;
    }
    value = Number(value);
    return { value: Number.isFinite(value) && value > 0 ? Math.round(value) : null, from };
  }
  return { value: null, from: "unknown" };
}

// Lines of `text` that fit: the first in firstW px, the rest in restW, at most maxLines (the last ending in "…" when
// text is left over). Breaks at spaces and at line breaks; a word wider than the line (or text without spaces, such
// as Korean or Chinese without them) breaks between characters.
function wrapText(ctx, text, firstW, restW, maxLines) {
  const fits = (s, k) => ctx.measureText(s).width <= (k === 0 ? firstW : restW);
  const lines = [];
  let cut = false;
  for (const para of String(text).split(/\r\n|\r|\n/)) {
    let line = "";
    for (const word of para.split(/(\s+)/)) {
      if (!word) continue;
      if (fits(line + word, lines.length)) { line += word; continue; }
      if (line.trim()) { lines.push(line.trimEnd()); line = ""; }
      if (/^\s+$/.test(word)) continue;
      for (const ch of word) { // longer than a line: by characters
        if (line && !fits(line + ch, lines.length)) { lines.push(line); line = ""; }
        line += ch;
      }
    }
    lines.push(line.trimEnd());
    if (lines.length > maxLines) { cut = true; break; }
  }
  if (lines.length > maxLines) cut = true;
  const out = lines.slice(0, maxLines);
  if (cut && out.length) {
    let last = out[out.length - 1];
    while (last && !fits(last + "…", out.length - 1)) last = last.slice(0, -1);
    out[out.length - 1] = last + "…";
  }
  return out;
}

function cleanBox(b) {
  const m = b?.metadata && typeof b.metadata === "object" ? b.metadata : {};
  let x = Number(b?.x) || 0, y = Number(b?.y) || 0, w = Number(b?.width) || 0, h = Number(b?.height) || 0;
  if (w < 0) { x += w; w = -w; }
  if (h < 0) { y += h; h = -h; }
  const meta = { ...m, type: m.type === "text" ? "text" : "obj", desc: String(m.desc ?? ""), text: String(m.text ?? "") };
  return { x: Math.round(x), y: Math.round(y), width: Math.round(w), height: Math.round(h), metadata: meta };
}

class BoxEditor {
  constructor(node) {
    this.node = node;
    this.state = { width: 1024, height: 1024, boxes: [] };
    this.undoStack = [];
    this.redoStack = [];
    this.selected = -1;
    this.drag = null; // {kind: "new" | "move" | "resize", index, handle, start, orig, before, moved}
    this.hover = null; // {index, handle}
    this.bgImage = null;
    this.view = { scale: 1, offX: 0, offY: 0 };
    this.build();
  }

  // ---- DOM ---------------------------------------------------------------------------------------------------
  build() {
    this.btnStyle = {
      padding: "2px 6px", fontSize: "11px", cursor: "pointer", borderRadius: "4px",
      border: "1px solid var(--border-color, #555)", background: "var(--comfy-input-bg, #222)",
      color: "var(--input-text, #ddd)",
    };
    this.root = el("div", {}, {
      display: "flex", flexDirection: "column", gap: "4px", width: "100%", height: "100%",
      boxSizing: "border-box", minHeight: "0", position: "relative", // an open text field is placed in the root
    });
    const bar = el("div", {}, { display: "flex", flexWrap: "wrap", gap: "3px", alignItems: "center" });
    const button = (label, title, fn) => {
      const b = el("button", { textContent: label, title, type: "button" }, this.btnStyle);
      b.addEventListener("click", (e) => { e.stopPropagation(); fn(); });
      bar.append(b);
      return b;
    };
    this.undoBtn = button("Undo", "Undo", () => this.undo());
    this.redoBtn = button("Redo", "Redo", () => this.redo());
    this.delBtn = button("Delete", "Delete the selected box", () => this.removeBox(this.selected));
    this.upBtn = button("▲ Earlier", "Move the selected box one number down (further back)", () => this.moveOrder(-1));
    this.downBtn = button("▼ Later", "Move the selected box one number up (further front)", () => this.moveOrder(1));
    button("Clear", "Delete all boxes (Undo brings them back)", () => this.clear());

    this.wrap = el("div", {}, { position: "relative", flex: "1 1 auto", minHeight: "120px", overflow: "hidden" });
    this.canvas = el("canvas", {}, {
      position: "absolute", left: "0", top: "0", width: "100%", height: "100%", touchAction: "none",
    });
    this.wrap.append(this.canvas);
    this.list = el("div", {}, {
      display: "flex", flexDirection: "column", gap: "2px", maxHeight: "40%", overflowY: "auto", flex: "0 0 auto",
    });
    this.info = el("div", {}, {
      fontSize: "10px", opacity: "0.7", color: "var(--input-text, #ddd)", whiteSpace: "nowrap",
      overflow: "hidden", textOverflow: "ellipsis",
    });
    this.root.append(bar, this.wrap, this.list, this.info);
    this.list.addEventListener("scroll", () => this.fitRows());

    const c = this.canvas;
    c.addEventListener("pointerdown", (e) => this.onDown(e));
    c.addEventListener("pointermove", (e) => this.onMove(e));
    c.addEventListener("pointerup", (e) => this.onUp(e));
    c.addEventListener("pointercancel", (e) => this.onUp(e));
    c.addEventListener("pointerleave", () => { if (!this.drag && this.hover) { this.hover = null; this.draw(); } });
    c.addEventListener("contextmenu", (e) => e.preventDefault());
    c.addEventListener("dblclick", (e) => {
      e.stopPropagation();
      e.preventDefault();
      const h = this.hit(this.toCanvas(e));
      if (!h) return;
      this.selected = h.index;
      this.draw();
      this.focusDesc(h.index);
    });
    this.resizeObserver = new ResizeObserver(() => this.draw());
    this.resizeObserver.observe(this.wrap);
  }

  destroy() {
    this.resizeObserver?.disconnect();
  }

  // One row per box: number, type, description, text (text boxes), delete.
  renderList() {
    this.list.replaceChildren();
    this.rows = this.state.boxes.map((b, i) => {
      const row = el("div", {}, {
        display: "flex", gap: "3px", alignItems: "flex-start", padding: "1px 2px", borderRadius: "3px",
        borderLeft: `4px solid ${boxColor(i)}`,
      });
      row.addEventListener("pointerdown", (e) => {
        e.stopPropagation();
        if (this.selected !== i) { this.selected = i; this.draw(); }
      });
      const num = el("span", { textContent: tag(i), title: "Box number (character_boxes, box_n)" },
        { fontSize: "11px", fontFamily: "monospace", minWidth: "16px", color: "var(--input-text, #ddd)" });
      const type = el("select", { title: "obj: an object or character; text: the text to render" },
        { ...this.btnStyle, padding: "1px 2px" });
      for (const t of ["obj", "text"]) type.append(el("option", { value: t, textContent: t }));
      type.value = b.metadata.type;
      type.addEventListener("change", () => {
        this.pushUndo();
        b.metadata.type = type.value;
        if (b.metadata.type !== "text") b.metadata.text = "";
        this.renderList();
        this.changed();
      });
      // A textarea: one clipped line while the row is not selected, the whole text wrapped while it is. The open
      // one floats over the editor (see fit), so opening it changes no row's height and the canvas keeps its size.
      // The description stays one line of text (Enter and pasted line breaks become spaces), as before; the text to
      // render keeps its line breaks (MOSS-Image takes "\n" in an item's text as a line break).
      const field = (key, placeholder, flex, multiline) => {
        const inp = el("textarea", { value: b.metadata[key] ?? "", placeholder, title: placeholder, rows: 1, spellcheck: false },
          { ...this.btnStyle, cursor: "text", width: "100%", padding: "1px 4px", resize: "none",
            overflow: "hidden", lineHeight: `${LINE}px`, height: `${LINE + 4}px`, fontFamily: "inherit",
            boxSizing: "border-box", display: "block", margin: "0" });
        const slot = el("div", {}, { flex, minWidth: "0", height: `${LINE + 4}px` }); // keeps the field's place
        slot.append(inp);
        inp.kludgeSlot = slot;
        let before = null;
        inp.addEventListener("focus", () => {
          before = this.snapshot();
          if (this.selected !== i) { this.selected = i; this.draw(); } else this.fitRows();
        });
        inp.addEventListener("blur", () => this.fitRows());
        if (!multiline) {
          inp.addEventListener("keydown", (e) => { if (e.key === "Enter") e.preventDefault(); });
        }
        inp.addEventListener("input", () => {
          if (!multiline && /[\r\n]/.test(inp.value)) {
            const at = inp.selectionStart;
            inp.value = inp.value.replace(/\r\n|\r|\n/g, " ");
            inp.setSelectionRange(at, at);
          }
          b.metadata[key] = inp.value;
          this.fit(inp, true);
          this.draw();
        });
        inp.addEventListener("change", () => {
          if (before !== null && before !== this.snapshot()) this.commitUndo(before);
          before = this.snapshot();
          this.changed();
        });
        // keys typed here belong to the field, not to the graph's shortcuts (Delete would remove the node)
        inp.addEventListener("keydown", (e) => e.stopPropagation());
        return slot;
      };
      const desc = field("desc", "description", "2 1 0", false);
      row.append(num, type, desc);
      if (b.metadata.type === "text") row.append(field("text", "text to render", "1 1 0", true));
      const del = el("button", { textContent: "✕", title: `Delete box ${tag(i)}`, type: "button" },
        { ...this.btnStyle, padding: "0 5px" });
      del.addEventListener("click", (e) => { e.stopPropagation(); this.removeBox(i); });
      row.append(del);
      for (const x of [type, del]) x.addEventListener("pointerdown", (e) => e.stopPropagation());
      this.list.append(row);
      return row;
    });
    this.fitRows();
  }

  // Open (wrapped, as tall as its text up to MAX_LINES) or closed (one clipped line) text field.
  // The open one is taken out of the row (position absolute in the root, which also lifts it out of the list's
  // scroll clip) over its own place, growing upward over the canvas, or downward when there is no room above.
  fit(inp, open) {
    const closedH = LINE + 4; // line + padding + border (border-box)
    const st = inp.style;
    inp.wrap = open ? "soft" : "off";
    st.whiteSpace = open ? "pre-wrap" : "pre";
    if (!open) {
      Object.assign(st, { position: "", left: "", top: "", width: "100%", zIndex: "", boxShadow: "",
        height: `${closedH}px`, overflowY: "hidden" });
      if (document.activeElement !== inp) { inp.scrollLeft = 0; inp.scrollTop = 0; }
      return;
    }
    const slot = inp.kludgeSlot;
    const left = slot.offsetLeft, top = slot.offsetTop - this.list.scrollTop; // offsetParent is the root
    Object.assign(st, { position: "absolute", left: `${left}px`, width: `${slot.offsetWidth}px`, zIndex: "5",
      boxShadow: "0 2px 8px rgba(0,0,0,0.6)", height: `${closedH}px` });
    const need = inp.scrollHeight + 2, cap = LINE * MAX_LINES + 4; // measured at the final width
    const h = Math.min(need, cap);
    st.height = `${h}px`;
    st.overflowY = need > cap ? "auto" : "hidden";
    st.top = `${top + closedH - h >= 0 ? top + closedH - h : top}px`;
  }

  // The selected box's row and a row being typed in are open, the others closed.
  fitRows() {
    (this.rows ?? []).forEach((r, i) => {
      const open = i === this.selected || r.contains(document.activeElement);
      r.querySelectorAll("textarea").forEach((t) => this.fit(t, open));
    });
  }

  // Type in a box's description (double-click on the box, or right after drawing it).
  focusDesc(i) {
    const t = this.rows?.[i]?.querySelector("textarea");
    if (!t) return;
    t.focus();
    t.setSelectionRange(t.value.length, t.value.length);
    this.fit(t, true);
  }

  // ---- value -------------------------------------------------------------------------------------------------
  sizeWidgets() {
    const find = (n) => this.node.widgets?.find((w) => w.name === n);
    return [find("width"), find("height")];
  }

  // The canvas size: the width / height widgets, or, when those inputs are linked, the value the linked node
  // gives (read from its widgets when it is a primitive, an Int node or Resolution Selector), else the size the
  // last run got. {W, H, from}: from is null (widgets), a node title, "last run" or "unknown".
  targetSize() {
    const [ww, hw] = this.sizeWidgets();
    const out = { W: Number(ww?.value) || this.state.width, H: Number(hw?.value) || this.state.height, from: null };
    const lw = linkedValue(this.node, "width"), lh = linkedValue(this.node, "height");
    if (!lw && !lh) return out;
    const from = [];
    for (const [key, lv, i] of [["W", lw, 0], ["H", lh, 1]]) {
      if (!lv) continue;
      if (lv.value != null) { out[key] = lv.value; from.push(lv.from); } else if (this.runDims) {
        out[key] = this.runDims[i]; from.push("last run");
      } else { // keep the size the box JSON was saved with (the last known one)
        out[key] = key === "W" ? this.state.width : this.state.height; from.push("unknown");
      }
    }
    out.from = [...new Set(from)].join(", ");
    return out;
  }

  // Keep the boxes in place (as fractions of the canvas) when the canvas size changes.
  syncSize(recordUndo = true) {
    const { W, H } = this.targetSize();
    if (W === this.state.width && H === this.state.height) return false;
    if (recordUndo) this.pushUndo();
    const sx = W / this.state.width, sy = H / this.state.height;
    this.state.boxes = this.state.boxes.map((b) => ({
      ...b, x: Math.round(b.x * sx), y: Math.round(b.y * sy),
      width: Math.round(b.width * sx), height: Math.round(b.height * sy),
    }));
    this.state.width = W;
    this.state.height = H;
    return true;
  }

  getValue() {
    this.syncSize();
    return JSON.stringify(this.state);
  }

  setValue(v) {
    let s = null;
    try {
      s = typeof v === "string" ? (v.trim() ? JSON.parse(v) : null) : v;
    } catch (err) {
      console.warn("[kludge Bounding Box Editor] boxes value is not JSON; keeping the current boxes", err);
      return;
    }
    const [ww, hw] = this.sizeWidgets();
    if (Array.isArray(s)) s = { boxes: Array.isArray(s[0]) ? s[0] : s }; // core editor_state list or [[...]] frame
    if (!s || typeof s !== "object") s = {};
    this.state = {
      width: Number(s.width) || Number(ww?.value) || 1024,
      height: Number(s.height) || Number(hw?.value) || 1024,
      boxes: (Array.isArray(s.boxes) ? s.boxes : []).filter((b) => b && typeof b === "object" && "x" in b).map(cleanBox),
    };
    this.selected = -1;
    this.drag = null;
    this.renderList();
    this.draw();
  }

  snapshot() {
    return JSON.stringify(this.state);
  }

  commitUndo(before) {
    this.undoStack.push(before);
    if (this.undoStack.length > UNDO_LIMIT) this.undoStack.shift();
    this.redoStack = [];
  }

  pushUndo() {
    this.commitUndo(this.snapshot());
  }

  restore(snap) {
    this.state = JSON.parse(snap);
    const [ww, hw] = this.sizeWidgets(); // put the widgets back too, so syncSize does not rescale
    if (ww && !linkedValue(this.node, "width")) ww.value = this.state.width;
    if (hw && !linkedValue(this.node, "height")) hw.value = this.state.height;
    if (this.selected >= this.state.boxes.length) this.selected = this.state.boxes.length - 1;
    this.renderList();
    this.changed();
  }

  undo() {
    if (!this.undoStack.length) return;
    this.redoStack.push(this.snapshot());
    this.restore(this.undoStack.pop());
  }

  redo() {
    if (!this.redoStack.length) return;
    this.undoStack.push(this.snapshot());
    this.restore(this.redoStack.pop());
  }

  // Tell the graph the value changed (marks the workflow modified, redraws).
  changed() {
    this.draw();
    const w = this.widget;
    if (w) w.callback?.(w.value);
    this.node.setDirtyCanvas?.(true, true);
    this.node.graph?.setDirtyCanvas?.(true, true);
  }

  // ---- edits -------------------------------------------------------------------------------------------------
  removeBox(i) {
    if (i < 0 || i >= this.state.boxes.length) return;
    this.pushUndo();
    this.state.boxes.splice(i, 1);
    this.selected = Math.min(i, this.state.boxes.length - 1);
    this.renderList();
    this.changed();
  }

  moveOrder(d) {
    const i = this.selected, j = i + d;
    const boxes = this.state.boxes;
    if (i < 0 || j < 0 || j >= boxes.length) return;
    this.pushUndo();
    [boxes[i], boxes[j]] = [boxes[j], boxes[i]];
    this.selected = j;
    this.renderList();
    this.changed();
  }

  clear() {
    if (!this.state.boxes.length) return;
    this.pushUndo();
    this.state.boxes = [];
    this.selected = -1;
    this.renderList();
    this.changed();
  }

  // ---- geometry ----------------------------------------------------------------------------------------------
  toCanvas(e) {
    const rect = this.canvas.getBoundingClientRect();
    const cssW = this.canvas.clientWidth || rect.width;
    const cssH = this.canvas.clientHeight || rect.height;
    const fx = ((e.clientX - rect.left) / rect.width) * cssW;
    const fy = ((e.clientY - rect.top) / rect.height) * cssH;
    const { scale, offX, offY } = this.view;
    return [(fx - offX) / scale, (fy - offY) / scale];
  }

  handles(b) {
    const x0 = b.x, y0 = b.y, x1 = b.x + b.width, y1 = b.y + b.height, mx = (x0 + x1) / 2, my = (y0 + y1) / 2;
    return { nw: [x0, y0], n: [mx, y0], ne: [x1, y0], e: [x1, my], se: [x1, y1], s: [mx, y1], sw: [x0, y1], w: [x0, my] };
  }

  // What is under the pointer: a handle of the selected box, then the box drawn on top (the highest number).
  hit(pt) {
    const reach = (HANDLE + 2) / Math.max(this.view.scale, 1e-6);
    const boxes = this.state.boxes;
    const sel = boxes[this.selected];
    if (sel) {
      for (const [h, [hx, hy]] of Object.entries(this.handles(sel))) {
        if (Math.abs(hx - pt[0]) <= reach && Math.abs(hy - pt[1]) <= reach) return { index: this.selected, handle: h };
      }
    }
    for (let i = boxes.length - 1; i >= 0; i--) {
      const b = boxes[i];
      if (pt[0] >= b.x && pt[0] <= b.x + b.width && pt[1] >= b.y && pt[1] <= b.y + b.height) return { index: i, handle: null };
    }
    return null;
  }

  clamp(v, lo, hi) { return Math.min(hi, Math.max(lo, v)); }

  // ---- pointer -----------------------------------------------------------------------------------------------
  onDown(e) {
    if (e.button !== 0) return;
    e.stopPropagation();
    e.preventDefault();
    if (document.activeElement && this.root.contains(document.activeElement)) document.activeElement.blur();
    if (this.syncSize()) this.changed();
    const pt = this.toCanvas(e);
    const { width: W, height: H } = this.state;
    const h = this.hit(pt);
    const before = this.snapshot();
    if (h) {
      this.selected = h.index;
      this.drag = {
        kind: h.handle ? "resize" : "move", index: h.index, handle: h.handle, start: pt,
        orig: { ...this.state.boxes[h.index] }, before, moved: false,
      };
    } else {
      const p = [this.clamp(pt[0], 0, W), this.clamp(pt[1], 0, H)];
      this.selected = -1;
      this.drag = { kind: "new", index: -1, start: p, before, moved: false };
    }
    this.canvas.setPointerCapture(e.pointerId);
    this.highlightRows();
    this.draw();
  }

  onMove(e) {
    const pt = this.toCanvas(e);
    if (!this.drag) {
      const h = this.hit(pt);
      const cursors = { nw: "nwse-resize", se: "nwse-resize", ne: "nesw-resize", sw: "nesw-resize", n: "ns-resize",
        s: "ns-resize", e: "ew-resize", w: "ew-resize" };
      const cursor = h ? (h.handle ? cursors[h.handle] : "move") : "crosshair";
      if (this.canvas.style.cursor !== cursor) this.canvas.style.cursor = cursor;
      const key = h ? `${h.index}/${h.handle}` : null;
      if (key !== this.hover) { this.hover = key; this.draw(); }
      return;
    }
    e.stopPropagation();
    const d = this.drag;
    const { width: W, height: H } = this.state;
    const dx = pt[0] - d.start[0], dy = pt[1] - d.start[1];
    if (!d.moved && Math.hypot(dx, dy) * this.view.scale < 2) return;
    d.moved = true;
    const boxes = this.state.boxes;
    if (d.kind === "new") {
      const p = [this.clamp(pt[0], 0, W), this.clamp(pt[1], 0, H)];
      const b = {
        x: Math.round(Math.min(d.start[0], p[0])), y: Math.round(Math.min(d.start[1], p[1])),
        width: Math.round(Math.abs(p[0] - d.start[0])), height: Math.round(Math.abs(p[1] - d.start[1])),
        metadata: { type: "obj", desc: "", text: "" },
      };
      if (d.index < 0) { boxes.push(b); d.index = boxes.length - 1; this.selected = d.index; } else boxes[d.index] = b;
    } else if (d.kind === "move") {
      const o = d.orig;
      boxes[d.index] = { ...o, x: Math.round(this.clamp(o.x + dx, 0, W - o.width)), y: Math.round(this.clamp(o.y + dy, 0, H - o.height)) };
    } else {
      const o = d.orig;
      let x0 = o.x, y0 = o.y, x1 = o.x + o.width, y1 = o.y + o.height;
      if (d.handle.includes("w")) x0 = this.clamp(x0 + dx, 0, W);
      if (d.handle.includes("e")) x1 = this.clamp(x1 + dx, 0, W);
      if (d.handle.includes("n")) y0 = this.clamp(y0 + dy, 0, H);
      if (d.handle.includes("s")) y1 = this.clamp(y1 + dy, 0, H);
      boxes[d.index] = {
        ...o, x: Math.round(Math.min(x0, x1)), y: Math.round(Math.min(y0, y1)),
        width: Math.max(1, Math.round(Math.abs(x1 - x0))), height: Math.max(1, Math.round(Math.abs(y1 - y0))),
      };
    }
    this.draw();
  }

  onUp(e) {
    const d = this.drag;
    if (!d) return;
    this.drag = null;
    try { this.canvas.releasePointerCapture(e.pointerId); } catch { /* already released */ }
    if (d.kind === "new" && d.index >= 0) {
      const b = this.state.boxes[d.index];
      if (Math.min(b.width, b.height) * this.view.scale < MIN_NEW) { // a click, not a box
        this.state.boxes.splice(d.index, 1);
        this.selected = -1;
        this.draw();
        return;
      }
    }
    if (d.moved) {
      this.commitUndo(d.before);
      if (d.kind === "new") {
        this.renderList();
        this.focusDesc(d.index); // type the description right away
      }
      this.changed();
    } else {
      this.draw();
    }
  }

  // ---- drawing -----------------------------------------------------------------------------------------------
  highlightRows() {
    (this.rows ?? []).forEach((r, i) => {
      r.style.background = i === this.selected ? "rgba(255,255,255,0.10)" : "";
    });
    this.fitRows();
  }

  draw() {
    const c = this.canvas;
    const cssW = c.clientWidth, cssH = c.clientHeight;
    if (!cssW || !cssH) return;
    const dpr = window.devicePixelRatio || 1;
    if (c.width !== Math.round(cssW * dpr) || c.height !== Math.round(cssH * dpr)) {
      c.width = Math.round(cssW * dpr);
      c.height = Math.round(cssH * dpr);
    }
    const ctx = c.getContext("2d");
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, cssW, cssH);
    const target = this.targetSize();
    if ((target.W !== this.state.width || target.H !== this.state.height) && !this.drag) this.syncSize(); // changed outside
    const { width: W, height: H } = this.state;
    const scale = Math.min(cssW / W, cssH / H);
    const offX = (cssW - W * scale) / 2, offY = (cssH - H * scale) / 2;
    this.view = { scale, offX, offY };
    const X = (x) => offX + x * scale, Y = (y) => offY + y * scale;

    ctx.fillStyle = "#202020";
    ctx.fillRect(offX, offY, W * scale, H * scale);
    if (this.bgImage) {
      ctx.globalAlpha = 0.6;
      ctx.drawImage(this.bgImage, offX, offY, W * scale, H * scale); // stretched like core's preview
      ctx.globalAlpha = 1;
    }
    ctx.strokeStyle = "rgba(255,255,255,0.25)";
    ctx.lineWidth = 1;
    ctx.strokeRect(offX + 0.5, offY + 0.5, W * scale - 1, H * scale - 1);

    const fs = 11;
    ctx.font = `${fs}px sans-serif`;
    ctx.textBaseline = "top";
    this.state.boxes.forEach((b, i) => {
      const sel = i === this.selected;
      const x0 = X(b.x), y0 = Y(b.y), w = b.width * scale, h = b.height * scale;
      ctx.fillStyle = boxColor(i, sel ? 0.22 : 0.12);
      ctx.fillRect(x0, y0, w, h);
      ctx.strokeStyle = boxColor(i);
      ctx.lineWidth = sel ? 2.5 : 1.5;
      ctx.strokeRect(x0, y0, w, h);
      // number tag, as in core's preview
      const t = tag(i);
      const tw = ctx.measureText(t).width + 6;
      ctx.fillStyle = boxColor(i);
      ctx.fillRect(x0, y0, tw, fs + 4);
      ctx.fillStyle = "#000";
      ctx.fillText(t, x0 + 3, y0 + 2);
      const m = b.metadata;
      const label = m.type === "text" && m.text ? `"${m.text}"${m.desc ? " — " + m.desc : ""}` : m.desc;
      if (label && w > tw + 12) {
        // wrapped to the box's width (the first line beside the number tag); "…" when it is taller than the box
        const lh = fs + 3;
        const lines = wrapText(ctx, label, w - tw - 8, w - 8, Math.max(1, Math.floor((h - 4) / lh)));
        ctx.save();
        ctx.beginPath();
        ctx.rect(x0, y0, w, h);
        ctx.clip();
        ctx.fillStyle = "#fff";
        ctx.shadowColor = "#000";
        ctx.shadowBlur = 3;
        lines.forEach((ln, k) => ctx.fillText(ln, k === 0 ? x0 + tw + 4 : x0 + 4, y0 + 2 + k * lh));
        ctx.restore();
      }
    });
    const sel = this.state.boxes[this.selected];
    if (sel) {
      for (const [hx, hy] of Object.values(this.handles(sel))) {
        ctx.fillStyle = "#fff";
        ctx.strokeStyle = "#000";
        ctx.lineWidth = 1;
        ctx.fillRect(X(hx) - HANDLE, Y(hy) - HANDLE, HANDLE * 2, HANDLE * 2);
        ctx.strokeRect(X(hx) - HANDLE + 0.5, Y(hy) - HANDLE + 0.5, HANDLE * 2 - 1, HANDLE * 2 - 1);
      }
    }

    const dis = (b, off) => { b.disabled = off; b.style.opacity = off ? "0.45" : "1"; };
    dis(this.undoBtn, !this.undoStack.length);
    dis(this.redoBtn, !this.redoStack.length);
    dis(this.delBtn, !sel);
    dis(this.upBtn, !sel || this.selected === 0);
    dis(this.downBtn, !sel || this.selected === this.state.boxes.length - 1);
    this.highlightRows();
    const b = this.drag?.index >= 0 ? this.state.boxes[this.drag.index] : sel;
    const pos = b ? `${tag(this.state.boxes.indexOf(b))}: ${b.x}, ${b.y}, ${b.width}×${b.height} · ` : "";
    const src = target.from === "unknown" ? " (linked size unknown: run once)" : target.from ? ` (from ${target.from})` : "";
    this.info.textContent = `${pos}${W}×${H}${src}, ${this.state.boxes.length} boxes · drag on empty space draws a box · `
      + "drag a box moves it · drag a handle resizes · later numbers are in front";
    this.info.style.color = target.from === "unknown" ? "#e9a23b" : "var(--input-text, #ddd)";
  }

  // Called on every canvas frame: follow a linked size that changed upstream (a Resolution Selector's ratio).
  poll() {
    if (this.drag || !this.canvas.clientWidth) return;
    const { W, H } = this.targetSize();
    if (W !== this.state.width || H !== this.state.height) {
      if (this.syncSize()) requestAnimationFrame(() => this.changed());
    }
  }

  // Background picture from the last run (the node's optional background input), like core's editor.
  setBackgroundFromRun(images) {
    const im = images?.[0];
    if (!im) return;
    const q = new URLSearchParams({ filename: im.filename, type: im.type || "temp", subfolder: im.subfolder || "" });
    const img = new Image();
    img.onload = () => { this.bgImage = img; this.draw(); };
    img.src = api.apiURL(`/view?${q}`);
  }
}

app.registerExtension({
  name: "kludge.BoundingBoxEditor",

  getCustomWidgets() {
    return {
      [WIDGET_TYPE](node, inputName) {
        const editor = new BoxEditor(node);
        const widget = node.addDOMWidget(inputName, WIDGET_TYPE, editor.root, {
          getValue: () => editor.getValue(),
          setValue: (v) => editor.setValue(v),
          getMinHeight: () => 320,
          hideOnZoom: false,
        });
        editor.widget = widget;
        node.kludgeBoxEditor = editor;
        const onRemove = widget.onRemove;
        widget.onRemove = function () {
          editor.destroy();
          return onRemove?.apply(this, arguments);
        };
        return { widget };
      },
    };
  },

  nodeCreated(node) {
    if (node.comfyClass !== NODE) return;
    const editor = node.kludgeBoxEditor;
    if (!editor) return;
    for (const name of ["width", "height"]) {
      const w = node.widgets?.find((x) => x.name === name);
      if (!w) continue;
      const cb = w.callback;
      w.callback = function () {
        const r = cb?.apply(this, arguments);
        if (editor.syncSize()) editor.changed();
        return r;
      };
    }
    const onExecuted = node.onExecuted;
    node.onExecuted = function (message) {
      const r = onExecuted?.apply(this, arguments);
      editor.setBackgroundFromRun(message?.background_images);
      const d = message?.dims; // the size the run got; used for linked inputs the editor cannot read
      if (Array.isArray(d) && d.length >= 2) {
        editor.runDims = [Number(d[0]), Number(d[1])];
        if (editor.syncSize()) editor.changed(); else editor.draw();
      }
      return r;
    };
    const onDrawForeground = node.onDrawForeground;
    node.onDrawForeground = function () {
      const r = onDrawForeground?.apply(this, arguments);
      editor.poll();
      return r;
    };
    const [w, h] = node.size;
    node.setSize?.([Math.max(w, 420), Math.max(h, 640)]);
    requestAnimationFrame(() => { editor.renderList(); editor.draw(); });
  },
});
