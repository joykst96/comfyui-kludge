// Pose Editor (kludge): edit a COCO-18 OpenPose skeleton inside the node.
// This pack's own code (MIT), written from scratch with the ComfyUI frontend's public extension API
// (app.registerExtension, getCustomWidgets, node.addDOMWidget, api.fetchApi) and the canvas 2D API.
// The widget's value is the pose JSON that pose_editor.py draws; this file only edits and previews it.

import { app } from "../../scripts/app.js";
import { api } from "../../scripts/api.js";
import { linkedValue, sizeSource, targetSize } from "./linked_size.js";

const NODE = "KludgePoseEditor";
const WIDGET_TYPE = "KLUDGE_POSE";

// Keep in step with pose_editor.py (COLORS, LIMBS, BODIES).
const COLORS = [[255, 0, 0], [255, 85, 0], [255, 170, 0], [255, 255, 0], [170, 255, 0], [85, 255, 0], [0, 255, 0],
  [0, 255, 85], [0, 255, 170], [0, 255, 255], [0, 170, 255], [0, 85, 255], [0, 0, 255], [85, 0, 255],
  [170, 0, 255], [255, 0, 255], [255, 0, 170], [255, 0, 85]];
const LIMBS = [[1, 2], [1, 5], [2, 3], [3, 4], [5, 6], [6, 7], [1, 8], [8, 9], [9, 10], [1, 11], [11, 12], [12, 13],
  [1, 0], [0, 14], [14, 16], [0, 15], [15, 17]];
// Body presets (see BODIES in pose_editor.py): x from the center line, y from the head top, unit = body height.
const BODIES = {
  female: [[0.0, 0.079], [0.0, 0.165], [-0.093, 0.179], [-0.139, 0.32], [-0.161, 0.475], [0.093, 0.179],
    [0.139, 0.32], [0.161, 0.475], [-0.047, 0.475], [-0.077, 0.716], [-0.106, 0.958], [0.047, 0.475],
    [0.077, 0.716], [0.106, 0.958], [-0.018, 0.06], [0.018, 0.06], [-0.045, 0.075], [0.045, 0.075]],
  male: [[0.0, 0.079], [0.0, 0.159], [-0.125, 0.173], [-0.168, 0.322], [-0.187, 0.478], [0.125, 0.173],
    [0.168, 0.322], [0.187, 0.478], [-0.046, 0.471], [-0.075, 0.715], [-0.105, 0.958], [0.046, 0.471],
    [0.075, 0.715], [0.105, 0.958], [-0.017, 0.061], [0.017, 0.061], [-0.041, 0.075], [0.041, 0.075]],
  child: [[0.0, 0.13], [0.0, 0.215], [-0.08, 0.227], [-0.116, 0.352], [-0.133, 0.471], [0.08, 0.227],
    [0.116, 0.352], [0.133, 0.471], [-0.044, 0.502], [-0.07, 0.715], [-0.096, 0.936], [0.044, 0.502],
    [0.07, 0.715], [0.096, 0.936], [-0.028, 0.11], [0.028, 0.11], [-0.065, 0.125], [0.065, 0.125]],
};
const BODY_LABELS = { female: "Female", male: "Male", child: "Child" };
const DEFAULT_BODY = "female";
const JOINT_NAMES = ["nose", "neck", "right shoulder", "right elbow", "right wrist", "left shoulder", "left elbow",
  "left wrist", "right hip", "right knee", "right ankle", "left hip", "left knee", "left ankle", "right eye",
  "left eye", "right ear", "left ear"];
const UNDO_LIMIT = 100;
const r1 = (v) => Math.round(v * 10) / 10;
const rgb = (c, a = 1) => `rgba(${c[0]},${c[1]},${c[2]},${a})`;

function templatePerson(W, H, body = DEFAULT_BODY, cx = W / 2) {
  const h = Math.min(0.85 * H, 2.2 * W);
  const top = (H - h) / 2;
  return (BODIES[body] ?? BODIES[DEFAULT_BODY]).map(([x, y]) => [r1(cx + x * h), r1(top + y * h), 1]);
}

// ---- placing a new person ------------------------------------------------------------------------------------------
const PLACE_PAD = 6; // joint disc radius plus a pixel or two: keep every disc inside the canvas
const PLACE_MIN_H = 160; // smallest body height (px) a new person is shrunk to; below it the face joints merge
const PLACE_SHRINK = 0.9;

// Bounding box [x0, y0, x1, y1] of a person's joints (hidden ones too), or null.
function personBox(p) {
  let b = null;
  for (const q of p) {
    if (!q) continue;
    if (!b) b = [q[0], q[1], q[0], q[1]];
    else b = [Math.min(b[0], q[0]), Math.min(b[1], q[1]), Math.max(b[2], q[0]), Math.max(b[3], q[1])];
  }
  return b;
}

// Distance between two boxes (0 when they touch or overlap) and their overlap area.
function boxGap(a, b) {
  const dx = Math.max(0, a[0] - b[2], b[0] - a[2]), dy = Math.max(0, a[1] - b[3], b[1] - a[3]);
  return Math.hypot(dx, dy);
}
function boxOverlap(a, b) {
  return Math.max(0, Math.min(a[2], b[2]) - Math.max(a[0], b[0])) * Math.max(0, Math.min(a[3], b[3]) - Math.max(a[1], b[1]));
}

// Where a new person goes: the full preset size if it fits, otherwise shrunk step by step (down to PLACE_MIN_H), into
// free space that keeps a gap to every existing person's box; among the free spots the one farthest from the others,
// standing on the default floor line if possible. Existing people are never moved. Returns
// {person, overlaps}; overlaps is true when no free spot exists and the least overlapping one was taken.
function placePerson(people, W, H, body = DEFAULT_BODY) {
  const tpl = BODIES[body] ?? BODIES[DEFAULT_BODY];
  const tb = personBox(tpl); // in units of the body height
  const h0 = Math.min(0.85 * H, 2.2 * W);
  const floor = (H + h0) / 2; // soles of a default person
  const gap = Math.max(12, 0.03 * Math.min(W, H));
  const others = people.map(personBox).filter(Boolean);
  const make = (h, x0, y0) => { // template scaled to h with its box's top-left at (x0, y0)
    const cx = x0 - tb[0] * h, top = y0 - tb[1] * h;
    return tpl.map(([x, y]) => [r1(cx + x * h), r1(top + y * h), 1]);
  };
  const minH = Math.min(h0, Math.max(PLACE_MIN_H, 0.25 * h0));
  let fallback = null;
  for (let h = h0; ; h = Math.max(minH, h * PLACE_SHRINK)) {
    const bw = (tb[2] - tb[0]) * h, bh = (tb[3] - tb[1]) * h;
    const xMax = W - PLACE_PAD - bw, yMax = H - PLACE_PAD - bh;
    if (xMax >= PLACE_PAD && yMax >= PLACE_PAD) {
      const yFloor = Math.min(yMax, Math.max(PLACE_PAD, floor - h + tb[1] * h)); // soles on the floor line
      const ys = [yFloor];
      const ny = Math.max(1, Math.ceil((yMax - PLACE_PAD) / Math.max(4, bh / 8)));
      for (let i = 0; i <= ny; i++) ys.push(PLACE_PAD + (yMax - PLACE_PAD) * i / ny);
      const nx = Math.max(1, Math.ceil((xMax - PLACE_PAD) / Math.max(2, W / 256)));
      let best = null;
      for (const [yi, y0] of ys.entries()) {
        for (let i = 0; i <= nx; i++) {
          const x0 = PLACE_PAD + (xMax - PLACE_PAD) * i / nx;
          const box = [x0, y0, x0 + bw, y0 + bh];
          const clear = others.length ? Math.min(...others.map((o) => boxGap(box, o))) : Infinity;
          if (clear >= gap) {
            // prefer the floor line, then the most room around, then the canvas center
            const score = [yi === 0 ? 1 : 0, Math.min(clear, W + H), -Math.abs(x0 + bw / 2 - W / 2) - Math.abs(y0 + bh / 2 - H / 2)];
            if (!best || score[0] > best.score[0] || (score[0] === best.score[0] && (score[1] > best.score[1]
              || (score[1] === best.score[1] && score[2] > best.score[2])))) best = { score, x0, y0 };
          } else if (h === minH) {
            const ov = others.reduce((s, o) => s + boxOverlap(box, [o[0] - gap, o[1] - gap, o[2] + gap, o[3] + gap]), 0);
            if (!fallback || ov < fallback.ov) fallback = { ov, x0, y0 };
          }
        }
        if (best && yi === 0) break; // a free spot on the floor line beats any other height
      }
      if (best) return { person: make(h, best.x0, best.y0), overlaps: false };
      if (h === minH && fallback) return { person: make(h, fallback.x0, fallback.y0), overlaps: true };
    }
    if (h === minH) return { person: templatePerson(W, H, body), overlaps: true }; // canvas smaller than one person
  }
}

function defaultPose(W = 512, H = 768) {
  return {
    width: W, height: H, people: [templatePerson(W, H)], body: DEFAULT_BODY, background: null, background_opacity: 0.5,
  };
}

// Same mapping as fit_point in pose_editor.py: uniform scale, centered.
function fitPoint(x, y, W0, H0, W, H) {
  const s = Math.min(W / W0, H / H0);
  return [(x - W0 / 2) * s + W / 2, (y - H0 / 2) * s + H / 2];
}

function el(tag, props = {}, style = {}) {
  const e = document.createElement(tag);
  Object.assign(e, props);
  Object.assign(e.style, style);
  return e;
}

class PoseEditor {
  constructor(node) {
    this.node = node;
    this.state = defaultPose();
    this.undoStack = [];
    this.redoStack = [];
    this.selected = 0; // selected person index, -1 for none
    this.drag = null; // {kind: "joint" | "person" | "group" | "box", person, joint, start, orig, moved}
    this.multi = []; // joints picked with a box drag: [[person, joint], ...]
    this.hover = null; // [person, joint]
    this.bgImage = null;
    this.bgKey = "";
    this.notice = ""; // a warning shown in the status line until the next edit
    this.view = { scale: 1, offX: 0, offY: 0 };
    this.build();
  }

  // ---- DOM ---------------------------------------------------------------------------------------------------
  build() {
    const btnStyle = {
      padding: "2px 6px", fontSize: "11px", cursor: "pointer", borderRadius: "4px",
      border: "1px solid var(--border-color, #555)", background: "var(--comfy-input-bg, #222)",
      color: "var(--input-text, #ddd)",
    };
    this.root = el("div", {}, {
      display: "flex", flexDirection: "column", gap: "4px", width: "100%", height: "100%",
      boxSizing: "border-box", minHeight: "0",
    });
    const bar = el("div", {}, { display: "flex", flexWrap: "wrap", gap: "3px", alignItems: "center" });
    const button = (label, title, fn) => {
      const b = el("button", { textContent: label, title, type: "button" }, btnStyle);
      b.addEventListener("click", (e) => { e.stopPropagation(); fn(); });
      bar.append(b);
      return b;
    };
    this.bodySelect = el("select", { title: "Body preset for + Person and Reset" }, { ...btnStyle, padding: "1px 2px" });
    for (const [k, label] of Object.entries(BODY_LABELS)) this.bodySelect.append(el("option", { value: k, textContent: label }));
    this.bodySelect.addEventListener("pointerdown", (e) => e.stopPropagation());
    this.bodySelect.addEventListener("change", () => {
      this.state.body = this.bodySelect.value;
      this.changed();
    });
    bar.append(this.bodySelect);
    button("+ Person", "Add a person with the chosen body preset", () => this.addPerson());
    button("− Person", "Remove the selected person", () => this.removePerson());
    button("Bigger", "Scale the selected person up around the neck", () => this.scalePerson(1.1));
    button("Smaller", "Scale the selected person down around the neck", () => this.scalePerson(1 / 1.1));
    this.undoBtn = button("Undo", "Undo", () => this.undo());
    this.redoBtn = button("Redo", "Redo", () => this.redo());
    button("Reset", "One person with the chosen body preset (undo brings the old pose back)", () => this.reset());
    button("Background…", "Load a picture to trace over (editor only, not in the output)", () => this.fileInput.click());
    this.sizeBtn = button("Fit size", "Set width and height to the background picture's size", () => this.sizeFromBackground());
    this.clearBgBtn = button("No BG", "Remove the background picture", () => this.setBackground(null));
    this.opacity = el("input", { type: "range", min: "0", max: "1", step: "0.05", title: "Background opacity" },
      { width: "60px" });
    this.opacity.addEventListener("input", () => {
      this.state.background_opacity = parseFloat(this.opacity.value);
      this.draw();
    });
    this.opacity.addEventListener("change", () => this.changed());
    bar.append(this.opacity);
    this.fileInput = el("input", { type: "file", accept: "image/*" }, { display: "none" });
    this.fileInput.addEventListener("change", () => this.uploadBackground());
    bar.append(this.fileInput);

    this.wrap = el("div", {}, { position: "relative", flex: "1 1 auto", minHeight: "120px", overflow: "hidden" });
    this.canvas = el("canvas", {}, {
      position: "absolute", left: "0", top: "0", width: "100%", height: "100%", touchAction: "none",
    });
    this.wrap.append(this.canvas);
    this.info = el("div", {}, {
      fontSize: "10px", opacity: "0.7", color: "var(--input-text, #ddd)", whiteSpace: "nowrap",
      overflow: "hidden", textOverflow: "ellipsis",
    });
    this.root.append(bar, this.wrap, this.info);

    const c = this.canvas;
    c.addEventListener("pointerdown", (e) => this.onDown(e));
    c.addEventListener("pointermove", (e) => this.onMove(e));
    c.addEventListener("pointerup", (e) => this.onUp(e));
    c.addEventListener("pointercancel", (e) => this.onUp(e));
    c.addEventListener("pointerleave", () => { if (!this.drag && this.hover) { this.hover = null; this.draw(); } });
    c.addEventListener("dblclick", (e) => this.onDouble(e));
    c.addEventListener("contextmenu", (e) => e.preventDefault());
    this.resizeObserver = new ResizeObserver(() => this.draw());
    this.resizeObserver.observe(this.wrap);
  }

  destroy() {
    this.resizeObserver?.disconnect();
  }

  // ---- value -------------------------------------------------------------------------------------------------
  sizeWidgets() {
    const find = (n) => this.node.widgets?.find((w) => w.name === n);
    return [find("width"), find("height")];
  }

  // The picture size (linked_size.js targetSize): widgets, the linked node's value, the last run's size.
  targetSize() {
    return targetSize(this.node, this.state, this.runDims);
  }

  // Refit the pose when the picture size (widgets or linked inputs) no longer matches it.
  syncSize(recordUndo = true) {
    const { W, H } = this.targetSize();
    if (W === this.state.width && H === this.state.height) return false;
    if (recordUndo) this.pushUndo();
    const { width: W0, height: H0 } = this.state;
    this.state.people = this.state.people.map((p) => p.map((q) => {
      if (!q) return q;
      const [x, y] = fitPoint(q[0], q[1], W0, H0, W, H);
      return [r1(x), r1(y), q.length > 2 ? q[2] : 1];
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
      console.warn("[kludge Pose Editor] pose value is not JSON; keeping the current pose", err);
      return;
    }
    if (!s || typeof s !== "object") s = defaultPose();
    if (Array.isArray(s)) s = { people: s };
    this.state = {
      width: Number(s.width) || this.state.width,
      height: Number(s.height) || this.state.height,
      people: Array.isArray(s.people) ? s.people.map((p) => Array.from({ length: 18 }, (_, k) => {
        const q = p?.[k];
        return Array.isArray(q) && q.length >= 2 ? [Number(q[0]), Number(q[1]), q.length > 2 ? (q[2] ? 1 : 0) : 1] : null;
      })) : [],
      body: BODIES[s.body] ? s.body : DEFAULT_BODY,
      background: s.background ?? null,
      background_opacity: s.background_opacity ?? 0.5,
    };
    this.selected = this.state.people.length ? 0 : -1;
    this.drag = null;
    this.multi = [];
    this.draw();
  }

  snapshot() {
    return JSON.stringify({ width: this.state.width, height: this.state.height, people: this.state.people });
  }

  pushUndo() {
    this.notice = "";
    this.undoStack.push(this.snapshot());
    if (this.undoStack.length > UNDO_LIMIT) this.undoStack.shift();
    this.redoStack = [];
  }

  restore(snap) {
    this.notice = "";
    const s = JSON.parse(snap);
    Object.assign(this.state, s);
    // put the widgets back too, so syncSize does not refit the restored pose
    const [ww, hw] = this.sizeWidgets();
    if (ww && !linkedValue(this.node, "width")) ww.value = s.width;
    if (hw && !linkedValue(this.node, "height")) hw.value = s.height;
    if (this.selected >= this.state.people.length) this.selected = this.state.people.length - 1;
    this.multi = [];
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
  addPerson() {
    this.syncSize();
    this.pushUndo();
    const { width: W, height: H } = this.state;
    const n = this.state.people.length;
    const { person, overlaps } = placePerson(this.state.people, W, H, this.state.body);
    this.state.people.push(person);
    this.selected = n;
    this.notice = overlaps ? "No free space: the new person overlaps others (OpenPose to 3D Body would mix their joints). "
      + "Move, scale down or remove someone." : "";
    this.changed();
  }

  removePerson() {
    if (!this.state.people.length) return;
    this.pushUndo();
    const i = this.selected >= 0 ? this.selected : this.state.people.length - 1;
    this.state.people.splice(i, 1);
    this.selected = Math.min(i, this.state.people.length - 1);
    this.multi = [];
    this.changed();
  }

  scalePerson(f) {
    const p = this.state.people[this.selected];
    if (!p) return;
    const c = p[1] ?? p.find((q) => q);
    if (!c) return;
    this.pushUndo();
    this.state.people[this.selected] = p.map((q) => q && [r1(c[0] + (q[0] - c[0]) * f), r1(c[1] + (q[1] - c[1]) * f), q[2]]);
    this.changed();
  }

  reset() {
    this.syncSize();
    this.pushUndo();
    this.state.people = [templatePerson(this.state.width, this.state.height, this.state.body)];
    this.selected = 0;
    this.multi = [];
    this.changed();
  }

  // ---- background --------------------------------------------------------------------------------------------
  async uploadBackground() {
    const file = this.fileInput.files?.[0];
    this.fileInput.value = "";
    if (!file) return;
    const body = new FormData();
    body.append("image", file);
    body.append("subfolder", "kludge_pose");
    body.append("type", "input");
    try {
      const res = await api.fetchApi("/upload/image", { method: "POST", body });
      if (!res.ok) throw new Error(`${res.status} ${res.statusText}`);
      const j = await res.json();
      this.setBackground({ filename: j.name, subfolder: j.subfolder ?? "", type: j.type ?? "input" });
    } catch (err) {
      console.error("[kludge Pose Editor] background upload failed", err);
      this.info.textContent = `Background upload failed: ${err.message ?? err}`;
    }
  }

  setBackground(bg) {
    this.state.background = bg;
    this.changed();
  }

  // Load the background picture when the JSON names a different one than the one shown.
  loadBackground() {
    const bg = this.state.background;
    const key = bg ? `${bg.type}/${bg.subfolder}/${bg.filename}` : "";
    if (key === this.bgKey) return;
    this.bgKey = key;
    this.bgImage = null;
    if (!bg) return;
    const img = new Image();
    img.onload = () => { if (this.bgKey === key) { this.bgImage = img; this.draw(); } };
    img.onerror = () => { if (this.bgKey === key) this.info.textContent = `Background not found: ${bg.filename}`; };
    const q = new URLSearchParams({ filename: bg.filename, type: bg.type || "input", subfolder: bg.subfolder || "" });
    img.src = api.apiURL(`/view?${q}`);
  }

  sizeFromBackground() {
    const img = this.bgImage;
    if (!img) return;
    const [ww, hw] = this.sizeWidgets();
    const r8 = (v, w) => {
      const o = w?.options ?? {};
      return Math.min(o.max ?? 4096, Math.max(o.min ?? 64, Math.round(v / 8) * 8));
    };
    // a linked input keeps its source's size: set it there
    if (ww && !linkedValue(this.node, "width")) ww.value = r8(img.naturalWidth, ww);
    if (hw && !linkedValue(this.node, "height")) hw.value = r8(img.naturalHeight, hw);
    if (this.syncSize()) this.changed();
  }

  // ---- geometry ----------------------------------------------------------------------------------------------
  toPose(e) {
    const rect = this.canvas.getBoundingClientRect();
    const cssW = this.canvas.clientWidth || rect.width;
    const cssH = this.canvas.clientHeight || rect.height;
    const fx = ((e.clientX - rect.left) / rect.width) * cssW;
    const fy = ((e.clientY - rect.top) / rect.height) * cssH;
    const { scale, offX, offY } = this.view;
    return [(fx - offX) / scale, (fy - offY) / scale];
  }

  // The joint under the pointer, preferring the selected person, then the ones drawn last.
  hit(pt) {
    const reach = 10 / Math.max(this.view.scale, 1e-6); // 10 screen pixels
    const people = this.state.people;
    const order = [...people.keys()].reverse();
    if (this.selected >= 0) order.sort((a, b) => (b === this.selected) - (a === this.selected));
    let best = null;
    for (const i of order) {
      people[i].forEach((q, k) => {
        if (!q) return;
        const d = Math.hypot(q[0] - pt[0], q[1] - pt[1]);
        if (d <= reach && (!best || d < best.d - 1e-9)) best = { d, person: i, joint: k };
      });
      if (best) break;
    }
    return best;
  }

  // The person whose bone (a limb between two shown joints) is under the pointer.
  hitBone(pt) {
    const reach = 6 / Math.max(this.view.scale, 1e-6);
    const people = this.state.people;
    const order = [...people.keys()].reverse();
    if (this.selected >= 0) order.sort((a, b) => (b === this.selected) - (a === this.selected));
    for (const i of order) {
      for (const [a, b] of LIMBS) {
        const qa = people[i][a], qb = people[i][b];
        if (!qa || !qb) continue;
        const vx = qb[0] - qa[0], vy = qb[1] - qa[1];
        const t = Math.max(0, Math.min(1, ((pt[0] - qa[0]) * vx + (pt[1] - qa[1]) * vy) / (vx * vx + vy * vy || 1)));
        if (Math.hypot(qa[0] + t * vx - pt[0], qa[1] + t * vy - pt[1]) <= reach) return { person: i, joint: -1 };
      }
    }
    return null;
  }

  clamp(v, lo, hi) { return Math.min(hi, Math.max(lo, v)); }

  // ---- pointer -----------------------------------------------------------------------------------------------
  onDown(e) {
    if (e.button !== 0) return;
    e.stopPropagation();
    e.preventDefault();
    this.syncSize();
    const pt = this.toPose(e);
    const h = this.hit(pt) ?? this.hitBone(pt);
    this.canvas.setPointerCapture(e.pointerId);
    if (!h) {
      // empty space: drag a box to pick joints (Shift adds to the picked ones); a plain click clears
      this.drag = { kind: "box", start: pt, end: pt, add: e.shiftKey, moved: false };
      this.draw();
      return;
    }
    if (h.joint >= 0 && !e.shiftKey && this.isPicked(h.person, h.joint) && this.multi.length > 1) {
      const orig = this.multi.map(([i, k]) => this.state.people[i]?.[k]?.slice()).filter(Boolean);
      this.drag = { kind: "group", start: pt, picks: this.multi.slice(), orig, before: this.snapshot(), moved: false };
      this.draw();
      return;
    }
    this.multi = [];
    this.selected = h.person;
    const person = this.state.people[h.person];
    this.drag = {
      kind: e.shiftKey || h.joint < 0 ? "person" : "joint", person: h.person, joint: h.joint, start: pt,
      orig: person.map((q) => q && q.slice()), before: this.snapshot(), moved: false,
    };
    this.draw();
  }

  isPicked(i, k) {
    return this.multi.some(([a, b]) => a === i && b === k);
  }

  // Joints inside the box from a to b (pose pixels).
  jointsIn(a, b) {
    const x0 = Math.min(a[0], b[0]), x1 = Math.max(a[0], b[0]), y0 = Math.min(a[1], b[1]), y1 = Math.max(a[1], b[1]);
    const out = [];
    this.state.people.forEach((p, i) => p.forEach((q, k) => {
      if (q && q[0] >= x0 && q[0] <= x1 && q[1] >= y0 && q[1] <= y1) out.push([i, k]);
    }));
    return out;
  }

  onMove(e) {
    const pt = this.toPose(e);
    if (!this.drag) {
      const h = this.hit(pt);
      const key = h ? [h.person, h.joint] : null;
      const cursor = h ? (e.shiftKey ? "move" : "grab") : this.hitBone(pt) ? "move" : "crosshair";
      if (this.canvas.style.cursor !== cursor) this.canvas.style.cursor = cursor;
      if (String(key) !== String(this.hover)) {
        this.hover = key;
        this.draw();
      }
      return;
    }
    e.stopPropagation();
    const d = this.drag;
    const { width: W, height: H } = this.state;
    let dx = pt[0] - d.start[0], dy = pt[1] - d.start[1];
    if (!d.moved && Math.hypot(dx, dy) * this.view.scale < 2) return;
    d.moved = true;
    if (d.kind === "box") {
      d.end = pt;
      this.draw();
      return;
    }
    if (d.kind === "group") {
      // move the picked joints together, keeping all of them inside the picture
      const xs = d.orig.map((o) => o[0]), ys = d.orig.map((o) => o[1]);
      dx = this.clamp(dx, -Math.min(...xs), W - Math.max(...xs));
      dy = this.clamp(dy, -Math.min(...ys), H - Math.max(...ys));
      d.picks.forEach(([i, k], n) => {
        const o = d.orig[n];
        if (o && this.state.people[i]) this.state.people[i][k] = [r1(o[0] + dx), r1(o[1] + dy), o[2]];
      });
      this.canvas.style.cursor = "grabbing";
      this.draw();
      return;
    }
    const person = this.state.people[d.person];
    if (d.kind === "joint") {
      const o = d.orig[d.joint];
      person[d.joint] = [r1(this.clamp(o[0] + dx, 0, W)), r1(this.clamp(o[1] + dy, 0, H)), o[2]];
    } else {
      d.orig.forEach((o, k) => { if (o) person[k] = [r1(o[0] + dx), r1(o[1] + dy), o[2]]; });
    }
    this.canvas.style.cursor = "grabbing";
    this.draw();
  }

  onUp(e) {
    const d = this.drag;
    if (!d) return;
    this.drag = null;
    try { this.canvas.releasePointerCapture(e.pointerId); } catch { /* already released */ }
    this.canvas.style.cursor = "default";
    if (d.kind === "box") {
      const got = d.moved ? this.jointsIn(d.start, d.end) : [];
      this.multi = d.add ? [...this.multi, ...got.filter(([i, k]) => !this.isPicked(i, k))] : got;
      const owners = new Set(this.multi.map(([i]) => i));
      if (!d.add || owners.size) this.selected = owners.size === 1 ? [...owners][0] : -1;
      this.draw();
      return;
    }
    if (d.moved) {
      this.notice = "";
      this.undoStack.push(d.before);
      if (this.undoStack.length > UNDO_LIMIT) this.undoStack.shift();
      this.redoStack = [];
      this.changed();
    } else {
      this.draw();
    }
  }

  // Double-click a joint: hide it (left out of the output) or show it again.
  onDouble(e) {
    e.stopPropagation();
    e.preventDefault();
    const h = this.hit(this.toPose(e));
    if (!h) return;
    this.pushUndo();
    const q = this.state.people[h.person][h.joint];
    q[2] = q[2] === 0 ? 1 : 0;
    this.changed();
  }

  // ---- drawing -----------------------------------------------------------------------------------------------
  draw() {
    const c = this.canvas;
    const cssW = c.clientWidth, cssH = c.clientHeight;
    if (!cssW || !cssH) return;
    this.loadBackground();
    const dpr = window.devicePixelRatio || 1;
    if (c.width !== Math.round(cssW * dpr) || c.height !== Math.round(cssH * dpr)) {
      c.width = Math.round(cssW * dpr);
      c.height = Math.round(cssH * dpr);
    }
    const ctx = c.getContext("2d");
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, cssW, cssH);
    const target = this.targetSize();
    if ((target.W !== this.state.width || target.H !== this.state.height) && !this.drag) {
      // size changed outside the editor (widgets or a linked node): refit now (undoable)
      this.syncSize();
    }
    const { width: W, height: H } = this.state;
    const scale = Math.min(cssW / W, cssH / H);
    const offX = (cssW - W * scale) / 2, offY = (cssH - H * scale) / 2;
    this.view = { scale, offX, offY };
    const X = (x) => offX + x * scale, Y = (y) => offY + y * scale;

    ctx.fillStyle = "#000";
    ctx.fillRect(offX, offY, W * scale, H * scale);
    if (this.bgImage && this.state.background) {
      const img = this.bgImage;
      const s = Math.min(W / img.naturalWidth, H / img.naturalHeight);
      const bw = img.naturalWidth * s, bh = img.naturalHeight * s;
      ctx.globalAlpha = this.state.background_opacity ?? 0.5;
      ctx.drawImage(img, X((W - bw) / 2), Y((H - bh) / 2), bw * scale, bh * scale);
      ctx.globalAlpha = 1;
    }
    ctx.strokeStyle = "rgba(255,255,255,0.25)";
    ctx.lineWidth = 1;
    ctx.strokeRect(offX + 0.5, offY + 0.5, W * scale - 1, H * scale - 1);

    const stick = Math.max(2, 8 * scale);
    const rad = Math.max(3.5, 4 * scale);
    ctx.lineCap = "round";
    this.state.people.forEach((p, i) => {
      const dim = this.selected >= 0 && i !== this.selected ? 0.55 : 1;
      LIMBS.forEach(([a, b], li) => {
        const qa = p[a], qb = p[b];
        if (!qa || !qb) return;
        const hidden = qa[2] === 0 || qb[2] === 0;
        ctx.strokeStyle = hidden ? "rgba(128,128,128,0.35)" : rgb(COLORS[li].map((v) => v * 0.6), dim);
        ctx.lineWidth = hidden ? 1 : stick;
        ctx.setLineDash(hidden ? [3, 3] : []);
        ctx.beginPath();
        ctx.moveTo(X(qa[0]), Y(qa[1]));
        ctx.lineTo(X(qb[0]), Y(qb[1]));
        ctx.stroke();
      });
      ctx.setLineDash([]);
    });
    this.state.people.forEach((p, i) => {
      const sel = i === this.selected;
      const dim = this.selected >= 0 && !sel ? 0.55 : 1;
      p.forEach((q, k) => {
        if (!q) return;
        const hov = this.hover && this.hover[0] === i && this.hover[1] === k;
        const r = hov ? rad * 1.5 : rad;
        if (this.isPicked(i, k)) {
          ctx.beginPath();
          ctx.arc(X(q[0]), Y(q[1]), r + 3, 0, Math.PI * 2);
          ctx.strokeStyle = "#fff";
          ctx.lineWidth = 2;
          ctx.stroke();
        }
        ctx.beginPath();
        ctx.arc(X(q[0]), Y(q[1]), r, 0, Math.PI * 2);
        if (q[2] === 0) {
          ctx.strokeStyle = "rgba(160,160,160,0.8)";
          ctx.lineWidth = 1.5;
          ctx.stroke();
        } else {
          ctx.fillStyle = rgb(COLORS[k], dim);
          ctx.fill();
          if (sel) {
            ctx.strokeStyle = "rgba(255,255,255,0.9)";
            ctx.lineWidth = 1;
            ctx.stroke();
          }
        }
      });
    });

    const box = this.drag?.kind === "box" && this.drag.moved ? this.drag : null;
    if (box) {
      const x0 = X(Math.min(box.start[0], box.end[0])), y0 = Y(Math.min(box.start[1], box.end[1]));
      ctx.setLineDash([4, 3]);
      ctx.strokeStyle = "rgba(255,255,255,0.85)";
      ctx.fillStyle = "rgba(255,255,255,0.08)";
      ctx.lineWidth = 1;
      ctx.fillRect(x0, y0, Math.abs(box.end[0] - box.start[0]) * scale, Math.abs(box.end[1] - box.start[1]) * scale);
      ctx.strokeRect(x0 + 0.5, y0 + 0.5, Math.abs(box.end[0] - box.start[0]) * scale, Math.abs(box.end[1] - box.start[1]) * scale);
      ctx.setLineDash([]);
    }

    this.undoBtn.disabled = !this.undoStack.length;
    this.redoBtn.disabled = !this.redoStack.length;
    this.undoBtn.style.opacity = this.undoBtn.disabled ? "0.45" : "1";
    this.redoBtn.style.opacity = this.redoBtn.disabled ? "0.45" : "1";
    const hasBg = !!this.state.background;
    this.sizeBtn.style.display = this.clearBgBtn.style.display = this.opacity.style.display = hasBg ? "" : "none";
    this.opacity.value = String(this.state.background_opacity ?? 0.5);
    this.bodySelect.value = this.state.body ?? DEFAULT_BODY;
    this.info.style.color = this.notice ? "var(--error-text, #f88)" : "var(--input-text, #ddd)";
    if (this.notice) {
      this.info.textContent = this.notice;
      this.info.title = this.notice;
    } else if (!this.info.textContent.startsWith("Background") || !hasBg) {
      const hv = this.hover ? `${JOINT_NAMES[this.hover[1]]} (person ${this.hover[0] + 1}) · ` : "";
      const picked = this.multi.length ? `${this.multi.length} joints picked: drag one to move them · ` : "";
      this.info.textContent = `${hv}${picked}${W}×${H}${sizeSource(target)}, ${this.state.people.length} people · drag a joint · drag a bone `
        + "(or Shift+drag) moves a person · drag empty space to pick joints (Shift adds) · double-click hides a joint";
    }
  }

  // Called on every canvas frame: follow a linked size that changed upstream (a Resolution Selector's ratio).
  poll() {
    if (this.drag || !this.canvas.clientWidth) return;
    const { W, H } = this.targetSize();
    if (W !== this.state.width || H !== this.state.height) {
      if (this.syncSize()) requestAnimationFrame(() => this.changed());
    }
  }
}

app.registerExtension({
  name: "kludge.PoseEditor",

  getCustomWidgets() {
    return {
      [WIDGET_TYPE](node, inputName) {
        const editor = new PoseEditor(node);
        const widget = node.addDOMWidget(inputName, WIDGET_TYPE, editor.root, {
          getValue: () => editor.getValue(),
          setValue: (v) => editor.setValue(v),
          getMinHeight: () => 260,
          hideOnZoom: false,
        });
        editor.widget = widget;
        node.kludgePoseEditor = editor;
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
    const editor = node.kludgePoseEditor;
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
    node.setSize?.([Math.max(w, 380), Math.max(h, 600)]);
    requestAnimationFrame(() => editor.draw());
  },
});
