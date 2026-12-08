// 3D Pose Editor (kludge): pose the MHR body in 3D inside the node.
// This pack's own code (MIT), written from scratch. The idea of a 3D pose editor for ControlNet comes from
// ZhUyU1997/open-pose-editor (MIT); none of its code or assets are used. Uses three.js (MIT, vendored in
// ./vendor/three, loaded only when a 3D Pose Editor node exists) and the ComfyUI frontend's extension API.
// The widget value is the JSON that pose3d_editor.py renders: bone rotations after the bind-local rotation,
// root offset and camera, in the same rig the renderer uses, so the output picture is what this view shows.
// With pose3d_in connected (e.g. OpenPose to 3D Body's pose3d) the editor follows the input until you edit; then
// your pose is rendered and the input ignored until "Load input" (state.follow_input). "Load input" also runs the
// nodes feeding pose3d_in on its own, so the pose shows here without running the whole workflow.

import { app } from "../../scripts/app.js";
import { api } from "../../scripts/api.js";
import { sizeSource, targetSize, watchLinkedSize } from "./linked_size.js";

const NODE = "KludgePose3DEditor";
const INPUT = "pose3d_in";
const WIDGET_TYPE = "KLUDGE_POSE3D";
const THREE_URL = new URL("./vendor/three/three.bundle.mjs", import.meta.url).href;
const DEFAULT_CAMERA = { pos: [0, 0.95, 3.4], target: [0, 0.88, 0], fov: 36 };
const UNDO_LIMIT = 100;
const DEFAULT_COLORS = ["#d6a85f", "#4fd0e0", "#d050d0", "#70d060"];

// Joints you can grab. The pelvis ("root") turns the whole body; Move mode shifts it.
const CONTROLS = [
  ["root", "pelvis"], ["c_spine1", "lower spine"], ["c_spine3", "upper spine"], ["c_neck", "neck"], ["c_head", "head"],
  ["l_clavicle", "left collarbone"], ["r_clavicle", "right collarbone"],
  ["l_uparm", "left shoulder"], ["r_uparm", "right shoulder"], ["l_lowarm", "left elbow"], ["r_lowarm", "right elbow"],
  ["l_wrist", "left wrist"], ["r_wrist", "right wrist"],
  ["l_upleg", "left hip"], ["r_upleg", "right hip"], ["l_lowleg", "left knee"], ["r_lowleg", "right knee"],
  ["l_foot", "left ankle"], ["r_foot", "right ankle"],
];
const CONTROL_NAME = Object.fromEntries(CONTROLS);
// Turning a wrist is split at the end of a drag: the twist about the forearm goes to *_wrist_twist (the bone the
// forearm twist bones follow), the rest stays on *_wrist.
const WRIST_TWIST = { l_wrist: "l_wrist_twist", r_wrist: "r_wrist_twist" };

let bodiesPromise = null;
// Body types offered by the server (pose3d.BODY_TYPES when it has them); the first is the default.
const loadBodies = () => (bodiesPromise ??= api.fetchApi("/kludge/pose3d/bodies")
  .then((r) => (r.ok ? r.json() : ["female"])).catch(() => ["female"]));

let threePromise = null;
const loadThree = () => (threePromise ??= import(THREE_URL));
const meshCache = {};

async function loadMesh(body) {
  meshCache[body] ??= (async () => {
    const res = await api.fetchApi(`/kludge/pose3d/mesh?body=${encodeURIComponent(body)}`);
    if (!res.ok) throw new Error((await res.text()) || `HTTP ${res.status}`);
    const stream = res.body.pipeThrough(new DecompressionStream("gzip"));
    return JSON.parse(await new Response(stream).text());
  })();
  try {
    return await meshCache[body];
  } catch (err) {
    delete meshCache[body];
    throw err;
  }
}

const el = (tag, attrs = {}, style = {}) => {
  const e = document.createElement(tag);
  Object.assign(e, attrs);
  Object.assign(e.style, style);
  return e;
};
const r5 = (v) => Math.round(v * 1e5) / 1e5;

// While dragging, OrbitControls (vendored three r187) listens for pointermove / pointerup on the document. Nodes 2.0
// stops pointer events inside a node before they reach the document, so the view would not turn there. The canvas
// (which holds the pointer capture) hands them on; each event is handled once, whichever listener sees it first.
function forwardOrbitDrag(orbit, canvas) {
  const seen = new WeakSet();
  const once = (f) => (e) => {
    if (seen.has(e)) return;
    seen.add(e);
    f(e);
  };
  // replaced before the first pointerdown, which is when OrbitControls adds (and later removes) these listeners
  orbit._onPointerMove = once(orbit._onPointerMove);
  orbit._onPointerUp = once(orbit._onPointerUp);
  canvas.addEventListener("pointermove", (e) => { if (orbit._pointers.length) orbit._onPointerMove(e); });
  canvas.addEventListener("pointerup", (e) => { if (orbit._pointers.length) orbit._onPointerUp(e); });
}

function defaultState(W = 832, H = 1216) {
  return {
    version: 1, width: W, height: H, camera: structuredClone(DEFAULT_CAMERA),
    people: [{ body: "", rotations: {}, root_t: [0, 0, 0] }],
  };
}

// ---- one posed body ----------------------------------------------------------------------------------------
class Person {
  constructor(T, mesh, body, color) {
    this.T = T;
    this.body = body;
    this.names = mesh.names;
    this.idx = Object.fromEntries(mesh.names.map((n, i) => [n, i]));
    this.bindQ = mesh.localTransforms.map((t) => new T.Quaternion(...t.quaternion));
    this.pose = mesh.names.map(() => new T.Quaternion());
    this.proc = mesh.proceduralRotations || [];
    // false for people from OpenPose to 3D Body: their twist bones stay as given, as that node rendered them
    this.procedural = true;
    this.group = new T.Group();
    this.bones = mesh.localTransforms.map((t, i) => {
      const b = new T.Bone();
      b.name = mesh.names[i];
      b.position.fromArray(t.position);
      b.quaternion.copy(this.bindQ[i]);
      b.scale.setScalar(t.scale ?? 1);
      return b;
    });
    mesh.parents.forEach((p, i) => { if (p >= 0) this.bones[p].add(this.bones[i]); });
    const nv = mesh.vertices.length / 3;
    const k = mesh.indices.length / nv;
    const geo = new T.BufferGeometry();
    geo.setAttribute("position", new T.Float32BufferAttribute(mesh.vertices, 3));
    geo.setIndex(mesh.faces);
    // three.js skins with 4 influences; the MHR export has exactly 4 (pose3d.py uses them the same way, unnormalised)
    const si = new Uint16Array(nv * 4), sw = new Float32Array(nv * 4);
    for (let v = 0; v < nv; v++) {
      for (let j = 0; j < Math.min(k, 4); j++) {
        si[v * 4 + j] = mesh.indices[v * k + j];
        sw[v * 4 + j] = mesh.weights[v * k + j];
      }
    }
    geo.setAttribute("skinIndex", new T.Uint16BufferAttribute(si, 4));
    geo.setAttribute("skinWeight", new T.Float32BufferAttribute(sw, 4));
    geo.computeVertexNormals();
    this.material = new T.MeshStandardMaterial({ color: color, roughness: 0.38, metalness: 0 });
    this.mesh = new T.SkinnedMesh(geo, this.material);
    this.mesh.frustumCulled = false;
    this.mesh.add(this.bones[0]);
    this.group.add(this.mesh);
    this.group.updateMatrixWorld(true);
    // SkinnedMesh bind, in property form: the Registry's scan reads the dot form as socket code (MAINTENANCE.md)
    this.mesh["bind"](new T.Skeleton(this.bones));
    this.mesh.userData.person = this;

    // joint handles
    this.handles = [];
    const geoH = new T.SphereGeometry(0.022, 12, 8);
    for (const [name] of CONTROLS) {
      if (!(name in this.idx)) continue;
      const m = new T.Mesh(geoH, new T.MeshBasicMaterial({ color: 0xffffff, depthTest: false, transparent: true,
        opacity: 0.85 }));
      m.renderOrder = 10;
      m.userData = { person: this, bone: name };
      this.handles.push(m);
    }
  }

  setColor(c) { this.material.color.set(c); }

  // bone.quaternion = bindQ * pose  (pose3d.Rig.globals_: local_r @ pose_r)
  applyBone(i) { this.bones[i].quaternion.copy(this.bindQ[i]).multiply(this.pose[i]); }

  readBone(i) { this.pose[i].copy(this.bindQ[i]).invert().multiply(this.bones[i].quaternion); }

  twistAngle(q, axis) {
    const c = [q.x, q.y, q.z][axis];
    let a = 2 * Math.atan2(c, q.w);
    if (a > Math.PI) a -= 2 * Math.PI;
    if (a < -Math.PI) a += 2 * Math.PI;
    return a;
  }

  // Source rotation for the twist bones: a wrist twist bone counts together with its wrist.
  sourcePose(i) {
    const name = this.names[i];
    if (name.endsWith("_wrist_twist")) {
      const w = this.idx[name.replace("_wrist_twist", "_wrist")];
      if (w !== undefined) return this.pose[i].clone().multiply(this.pose[w]);
    }
    return this.pose[i];
  }

  // Twist bones follow a fraction of their source's twist (proceduralRotations of the MHR export).
  updateProcedural() {
    if (!this.procedural) return;
    const T = this.T;
    const axes = [new T.Vector3(1, 0, 0), new T.Vector3(0, 1, 0), new T.Vector3(0, 0, 1)];
    for (const pr of this.proc) {
      const q = new T.Quaternion();
      pr.axes.forEach((terms, a) => {
        let ang = 0;
        for (const [src, sa, w] of terms) ang += w * this.twistAngle(this.sourcePose(src), sa);
        if (ang) q.multiply(new T.Quaternion().setFromAxisAngle(axes[a], ang));
      });
      this.pose[pr.bone].copy(q);
      this.applyBone(pr.bone);
    }
  }

  // Move the twist of a wrist onto its *_wrist_twist bone (same frame; see WRIST_TWIST).
  rebalanceWrist(name) {
    const T = this.T;
    const tw = WRIST_TWIST[name];
    if (!tw || !(tw in this.idx)) return;
    const w = this.idx[name], t = this.idx[tw];
    const total = this.pose[t].clone().multiply(this.pose[w]);
    const ang = this.twistAngle(total, 0);
    this.pose[t].setFromAxisAngle(new T.Vector3(1, 0, 0), ang);
    this.pose[w].copy(this.pose[t]).invert().multiply(total);
    this.applyBone(t);
    this.applyBone(w);
  }

  setState(p) {
    this.procedural = p.procedural !== false;
    for (let i = 0; i < this.pose.length; i++) this.pose[i].identity();
    for (const [name, q] of Object.entries(p.rotations || {})) {
      const i = this.idx[name];
      if (i === undefined || !Array.isArray(q) || q.length !== 4) continue;
      this.pose[i].set(q[0], q[1], q[2], q[3]).normalize();
    }
    this.pose.forEach((_, i) => this.applyBone(i));
    this.updateProcedural();
    this.group.position.fromArray(p.root_t || [0, 0, 0]);
  }

  getState() {
    const rotations = {};
    this.pose.forEach((q, i) => {
      if (Math.abs(q.w) < 0.999999) rotations[this.names[i]] = [r5(q.x), r5(q.y), r5(q.z), r5(q.w)];
    });
    const out = { body: this.body, rotations, root_t: this.group.position.toArray().map(r5) };
    if (!this.procedural) out.procedural = false;
    return out;
  }

  updateHandles() {
    this.group.updateMatrixWorld(true);
    const v = new this.T.Vector3();
    for (const h of this.handles) {
      this.bones[this.idx[h.userData.bone]].getWorldPosition(v);
      h.position.copy(v);
    }
  }
}

// ---- the editor --------------------------------------------------------------------------------------------
class Pose3DEditor {
  constructor(node) {
    this.node = node;
    this.state = defaultState();
    this.people = [];
    this.selected = null; // {person, bone}
    this.mode = "rotate";
    this.undo = [];
    this.loadToken = 0;

    this.root = el("div", {}, { display: "flex", flexDirection: "column", width: "100%", height: "100%" });
    this.panel = el("div", {}, {
      display: "flex", flexDirection: "column", width: "100%", height: "100%", gap: "4px", boxSizing: "border-box",
    });
    // same look as the 2D Pose Editor's and Bounding Box Editor's toolbars
    const btnStyle = {
      padding: "2px 6px", fontSize: "11px", cursor: "pointer", borderRadius: "4px",
      border: "1px solid var(--border-color, #555)", background: "var(--comfy-input-bg, #222)",
      color: "var(--input-text, #ddd)",
    };
    this.root.append(this.panel);
    const bar = el("div", {}, { display: "flex", flexWrap: "wrap", gap: "3px", alignItems: "center" });
    const btn = (label, title, fn) => {
      const b = el("button", { textContent: label, title, type: "button" }, btnStyle);
      b.addEventListener("click", (e) => { e.stopPropagation(); fn(); });
      bar.append(b);
      return b;
    };
    this.undoBtn = btn("Undo", "Undo the last change", () => this.doUndo());
    this.modeBtn = btn("Turn", "Turn joints / move the selected person (pelvis)", () => this.toggleMode());
    btn("Reset pose", "Rest pose for the selected person", () => this.resetPose());
    btn("Mirror", "Mirror the selected person's pose left/right", () => this.mirror());
    btn("Reset view", "Default camera (the input's camera for a pose from pose3d_in)", () => this.resetView());
    this.bodySel = el("select", { title: "Body of the selected person, and of new people" },
      { ...btnStyle, padding: "1px 2px" });
    this.bodySel.addEventListener("change", () => this.setBody(this.bodySel.value));
    bar.append(this.bodySel);
    btn("+ Person", "Add a person with the chosen body", () => this.addPerson(this.bodySel.value));
    btn("Delete", "Delete the selected person", () => this.deletePerson());
    bar.append(el("span", { textContent: "fov" }, { fontSize: "11px", opacity: "0.7", marginLeft: "4px" }));
    this.fov = el("input", { type: "number", min: "10", max: "90", step: "1", title: "Vertical field of view (degrees)" },
      { ...btnStyle, cursor: "text", width: "44px", padding: "1px 4px" });
    this.fov.addEventListener("change", () => {
      this.pushUndo();
      this.state.camera.fov = Math.min(90, Math.max(10, Number(this.fov.value) || 36));
      this.applyCamera();
      this.changed();
    });
    bar.append(this.fov);
    this.bigBtn = btn("Big", "Open the editor large / back into the node", () => this.toggleBig());
    // shown while pose3d_in is connected
    this.inBar = el("div", {}, { display: "none", gap: "6px", alignItems: "center", fontSize: "11px" });
    this.inLabel = el("span");
    this.followBtn = el("button", { textContent: "Load input", type: "button",
      title: "Run only the nodes that feed pose3d_in, show their pose here and follow the input again" },
    { ...btnStyle, flex: "0 0 auto" });
    this.followBtn.addEventListener("click", (e) => { e.stopPropagation(); this.loadInput(); });
    this.inBar.append(this.inLabel, this.followBtn);

    this.wrap = el("div", {}, {
      position: "relative", flex: "1 1 auto", minHeight: "160px", overflow: "hidden", background: "#111",
    });
    this.info = el("div", {}, {
      fontSize: "10px", opacity: "0.7", color: "var(--input-text, #ddd)", whiteSpace: "nowrap", overflow: "hidden",
      textOverflow: "ellipsis",
    });
    this.panel.append(bar, this.inBar, this.wrap, this.info);
    this.info.textContent = "Loading three.js and the MHR body...";
    this.updateUndo();
    this.resizeObserver = new ResizeObserver(() => this.layout());
    this.resizeObserver.observe(this.wrap);
    this.ready = this.init().catch((err) => {
      console.error("[kludge 3D Pose Editor]", err);
      this.info.textContent = `3D Pose Editor failed: ${err.message || err}`;
    });
  }

  async init() {
    const [T, bodies] = await Promise.all([loadThree(), loadBodies()]);
    this.T = T;
    this.bodies = bodies.length ? bodies : ["female"];
    this.bodySel.replaceChildren(...this.bodies.map((b) => el("option", { value: b, textContent: b })));
    const canvas = el("canvas", {}, { position: "absolute", touchAction: "none", outline: "1px solid #555" });
    this.canvas = canvas;
    this.wrap.append(canvas);
    this.renderer = new T.WebGLRenderer({ canvas, antialias: true });
    this.renderer.setPixelRatio(window.devicePixelRatio || 1);
    this.renderer.toneMapping = T.ACESFilmicToneMapping;
    this.renderer.outputColorSpace = T.SRGBColorSpace;
    this.scene = new T.Scene();
    this.scene.background = new T.Color(0x000000);
    // same lights as pose3d.render: hemisphere sky/ground + key light from (-2, 3.05, 3)
    this.scene.add(new T.HemisphereLight(0xc9dcff, 0x253044, 1.7));
    const key = new T.DirectionalLight(0xffffff, 3.2);
    key.position.set(-2, 3.05, 3);
    this.scene.add(key);
    this.grid = new T.GridHelper(4, 8, 0x444444, 0x2a2a2a);
    this.scene.add(this.grid);
    this.camera = new T.PerspectiveCamera(36, 1, 0.05, 100);
    this.orbit = new T.OrbitControls(this.camera, canvas);
    this.orbit.enableDamping = false;
    forwardOrbitDrag(this.orbit, canvas);
    this.orbit.addEventListener("change", () => this.requestDraw());
    this.orbit.addEventListener("end", () => this.saveCamera());
    this.tc = new T.TransformControls(this.camera, canvas);
    this.tc.setSpace("local");
    this.tc.setSize(0.7);
    this.scene.add(this.tc.getHelper());
    this.tc.addEventListener("change", () => this.requestDraw());
    this.tc.addEventListener("dragging-changed", (e) => {
      this.orbit.enabled = !e.value;
      if (e.value) this.pushUndo();
      else this.endDrag();
    });
    this.tc.addEventListener("objectChange", () => this.onObjectChange());
    this.raycaster = new T.Raycaster();

    let down = null;
    canvas.addEventListener("pointerdown", (e) => { down = [e.clientX, e.clientY]; });
    canvas.addEventListener("pointerup", (e) => {
      if (!down || e.button !== 0) return;
      const moved = Math.hypot(e.clientX - down[0], e.clientY - down[1]);
      down = null;
      if (moved < 4 && !this.tc.dragging) this.pick(e);
    });
    canvas.addEventListener("contextmenu", (e) => e.preventDefault());
    canvas.addEventListener("wheel", (e) => e.stopPropagation(), { passive: true });
    await this.rebuild();
  }

  destroy() {
    this.resizeObserver?.disconnect();
    this.overlay?.remove();
    this.tc?.dispose();
    this.orbit?.dispose();
    this.renderer?.dispose();
  }

  // ---- value -------------------------------------------------------------------------------------------------
  sizeWidgets() {
    const find = (n) => this.node.widgets?.find((w) => w.name === n);
    return [find("width"), find("height")];
  }

  // The picture size: while following an input it got, the input's own size (pose3d_editor.py renders that);
  // else linked_size.js targetSize (widgets, the linked node's value, the last run's size).
  targetSize() {
    if (this.state.follow_input !== false && this.appliedInput != null && this.inputLinked()) {
      return { W: this.state.width, H: this.state.height, from: "pose3d_in" };
    }
    return targetSize(this.node, this.state, this.runDims);
  }

  syncState() {
    const { W, H } = this.targetSize();
    this.state.width = W;
    this.state.height = H;
    // until the bodies of the current state are built, the state itself is the truth
    if (this.built) this.state.people = this.people.map((p) => p.getState());
    return this.state;
  }

  getValue() {
    return JSON.stringify(this.syncState());
  }

  setValue(v) {
    let s;
    try {
      s = typeof v === "string" ? (v.trim() ? JSON.parse(v) : null) : v;
    } catch (err) {
      console.warn("[kludge 3D Pose Editor] value is not JSON; keeping the current pose", err);
      return;
    }
    if (!s || typeof s !== "object") s = defaultState();
    this.state = {
      version: 1, width: Number(s.width) || this.state.width, height: Number(s.height) || this.state.height,
      camera: { ...DEFAULT_CAMERA, ...(s.camera || {}) },
      people: Array.isArray(s.people) ? s.people.filter((p) => p && typeof p === "object") : [],
    };
    for (const k of ["follow_input", "home_camera", "floor_y"]) if (k in s) this.state[k] = s[k];
    this.updateInputStatus();
    if (this.T) this.rebuild();
  }

  // edit = a change the user made: while pose3d_in is connected it stops the editor following the input
  changed({ edit = true } = {}) {
    if (edit && this.state.follow_input !== false && this.inputLinked()) {
      this.state.follow_input = false;
      this.updateInputStatus();
    }
    this.syncState();
    this.node.setDirtyCanvas?.(true, true);
    app.graph?.setDirtyCanvas?.(true, true);
  }

  pushUndo() {
    this.undo.push(JSON.stringify(this.syncState()));
    if (this.undo.length > UNDO_LIMIT) this.undo.shift();
    this.updateUndo();
  }

  doUndo() {
    const s = this.undo.pop();
    if (!s) return;
    const sel = this.selected && { i: this.people.indexOf(this.selected.person), bone: this.selected.bone };
    const follow = this.state.follow_input;
    this.state = JSON.parse(s);
    if (follow === undefined) delete this.state.follow_input; else this.state.follow_input = follow;
    this.rebuild(sel);
    this.changed();
    this.updateUndo();
  }

  updateUndo() {
    this.undoBtn.disabled = !this.undo.length;
    this.undoBtn.style.opacity = this.undoBtn.disabled ? "0.45" : "1";
  }

  // ---- scene -------------------------------------------------------------------------------------------------
  colors() {
    const w = this.node.widgets?.find((x) => x.name === "body_colors");
    const c = String(w?.value ?? "").split(",").map((x) => x.trim()).filter((x) => /^#?[0-9a-f]{6}$/i.test(x));
    return (c.length ? c : DEFAULT_COLORS).map((x) => (x.startsWith("#") ? x : `#${x}`));
  }

  async rebuild(sel = null) {
    const token = ++this.loadToken;
    this.built = false;
    const T = this.T;
    const specs = this.state.people.length ? this.state.people : [];
    let meshes;
    try {
      meshes = await Promise.all(specs.map((p) => loadMesh(this.bodyOf(p))));
    } catch (err) {
      this.info.textContent = `Could not load the MHR body: ${err.message || err}`;
      return;
    }
    if (token !== this.loadToken) return;
    this.tc.detach();
    for (const p of this.people) {
      this.scene.remove(p.group);
      p.handles.forEach((h) => this.scene.remove(h));
      p.mesh.geometry.dispose();
    }
    const cols = this.colors();
    this.people = specs.map((p, i) => {
      const person = new Person(T, meshes[i], this.bodyOf(p), cols[i % cols.length]);
      person.setState(p);
      this.scene.add(person.group);
      person.handles.forEach((h) => this.scene.add(h));
      return person;
    });
    this.built = true;
    this.selected = null;
    if (sel && this.people[sel.i]) this.select(this.people[sel.i], sel.bone);
    this.applyCamera();
    this.layout();
    this.updateInfo();
  }

  // ---- pose3d_in ---------------------------------------------------------------------------------------------
  inputLinked() {
    return this.node.inputs?.find((i) => i.name === INPUT)?.link != null;
  }

  updateInputStatus() {
    if (!this.inBar) return;
    const linked = this.inputLinked();
    this.inBar.style.display = linked ? "flex" : "none";
    if (!linked) return;
    const follow = this.state.follow_input !== false;
    this.inLabel.textContent = follow ? "\u25cf Following pose3d_in: each run (or Load input) shows the input here"
      : "\u25cf Your edit: runs render this pose, pose3d_in is ignored";
    this.inLabel.style.color = follow ? "#6c6" : "#e9a040";
  }

  // A run sent the input it got (pose3d_editor.py, ui "pose3d_in").
  onExecuted(msg) {
    const text = msg?.[INPUT]?.[0];
    if (typeof text !== "string") return;
    this.lastInput = text;
    if (this.state.follow_input !== false && text !== this.appliedInput) this.applyInput(text);
  }

  applyInput(text) {
    let s;
    try { s = JSON.parse(text); } catch (err) {
      console.warn("[kludge 3D Pose Editor] pose3d_in is not JSON", err);
      return;
    }
    // the run rendered the input at its own size; the editor's frame follows
    const [ww, hw] = this.sizeWidgets();
    if (ww && Number(s.width)) ww.value = Number(s.width);
    if (hw && Number(s.height)) hw.value = Number(s.height);
    this.appliedInput = text;
    this.setValue({ ...s, follow_input: true });
    this.changed({ edit: false });
  }

  followInput(text = this.lastInput) {
    this.pushUndo();
    this.state.follow_input = true;
    this.appliedInput = null;
    if (text) this.applyInput(text);
    this.updateInputStatus();
    this.changed({ edit: false });
  }

  // "Load input": queue only the nodes upstream of pose3d_in, ending in the core "Preview as Text" node
  // (PreviewAny, an output node, so the server runs the chain without this node's outputs being connected).
  // Upstream results the server already has are reused from its cache.
  async loadInput() {
    if (this.fetching) return;
    this.fetching = true;
    this.followBtn.disabled = true;
    const say = (t) => { this.info.textContent = t; };
    try {
      say("Running the nodes that feed pose3d_in...");
      const text = await this.fetchInput();
      this.lastInput = text;
      this.followInput(text);
      this.updateInfo();
    } catch (err) {
      console.warn("[kludge 3D Pose Editor] Load input", err);
      say(`Load input failed: ${err.message || err}`);
    } finally {
      this.fetching = false;
      this.followBtn.disabled = false;
    }
  }

  async fetchInput() {
    const { output } = await app.graphToPrompt();
    // this node's id in the prompt: its own id, or "<subgraph path>:<id>" inside a subgraph
    const id = String(this.node.id);
    const mine = Object.keys(output).filter((k) => output[k].class_type === NODE && (k === id || k.endsWith(`:${id}`)));
    const link = mine.length === 1 ? output[mine[0]].inputs?.[INPUT] : null;
    if (!Array.isArray(link)) throw new Error("pose3d_in has no node feeding it (is it bypassed or muted?)");
    const prompt = {};
    const visit = (k) => {
      if (prompt[k] || !output[k]) return;
      prompt[k] = output[k];
      for (const v of Object.values(output[k].inputs || {})) if (Array.isArray(v) && v.length === 2) visit(String(v[0]));
    };
    visit(String(link[0]));
    const helper = `kludge_pose3d_in_${id.replace(/\W/g, "_")}`;
    prompt[helper] = { class_type: "PreviewAny", inputs: { source: link }, _meta: { title: "3D Pose Editor: Load input" } };

    let done;
    const result = new Promise((resolve, reject) => { done = { resolve, reject }; });
    let pid = null;
    const early = [];  // messages that arrive before /prompt answers
    const handle = (type, d) => {
      if (pid == null) { early.push([type, d]); return; }
      if (d?.prompt_id !== pid) return;
      if (type === "executed" && d.node === helper) {
        const t = d.output?.text?.[0];
        if (typeof t === "string") done.resolve(t); else done.reject(new Error("the input gave no text"));
      } else if (type === "execution_error") {
        done.reject(new Error(`${d.node_type || "a node"}: ${d.exception_message || "error"}`));
      } else if (type === "execution_interrupted") {
        done.reject(new Error("interrupted"));
      } else if (type === "execution_success") {
        // the result normally came with "executed"; history covers a missed message
        api.fetchApi(`/history/${pid}`).then((r) => r.json()).then((h) => {
          const t = h?.[pid]?.outputs?.[helper]?.text?.[0];
          if (typeof t === "string") done.resolve(t); else done.reject(new Error("the input gave no text"));
        }, done.reject);
      }
    };
    const types = ["executed", "execution_error", "execution_interrupted", "execution_success"];
    const listeners = types.map((t) => [t, (e) => handle(t, e.detail)]);
    listeners.forEach(([t, f]) => api.addEventListener(t, f));
    try {
      const res = await api.fetchApi("/prompt", {
        method: "POST", headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ client_id: api.clientId ?? api.initialClientId, prompt }),
      });
      const body = await res.json().catch(() => ({}));
      if (!res.ok || !body.prompt_id) {
        const ne = Object.values(body.node_errors || {})[0];
        const why = ne?.errors?.[0] ? `${ne.class_type}: ${ne.errors[0].message} ${ne.errors[0].details || ""}`
          : body.error?.message || `HTTP ${res.status}`;
        throw new Error(why.trim());
      }
      pid = body.prompt_id;
      this.info.textContent = "Waiting for the queue to run the nodes that feed pose3d_in...";
      early.splice(0).forEach(([t, d]) => handle(t, d));
      return await result;
    } finally {
      listeners.forEach(([t, f]) => api.removeEventListener(t, f));
    }
  }

  applyCamera() {
    if (!this.camera) return;
    const c = this.state.camera;
    this.camera.position.fromArray(c.pos);
    this.orbit.target.fromArray(c.target);
    this.camera.fov = c.fov;
    this.camera.updateProjectionMatrix();
    this.orbit.update();
    this.fov.value = String(c.fov);
    this.grid.position.y = Number(this.state.floor_y) || 0;
    this.requestDraw();
  }

  saveCamera() {
    const before = JSON.stringify(this.state.camera);
    this.state.camera = {
      pos: this.camera.position.toArray().map(r5), target: this.orbit.target.toArray().map(r5), fov: this.camera.fov,
    };
    if (JSON.stringify(this.state.camera) !== before) {
      this.undo.push(JSON.stringify({ ...this.syncState(), camera: JSON.parse(before) }));
      this.updateUndo();
      this.changed();
    }
  }

  resetView() {
    this.pushUndo();
    this.state.camera = structuredClone(this.state.home_camera || DEFAULT_CAMERA);
    this.applyCamera();
    this.changed();
  }

  // Fit the output's aspect inside the view; the canvas shows exactly the output frame.
  layout() {
    if (!this.renderer) return;
    const { W: aw, H: ah } = this.targetSize();
    this.laidOut = [aw, ah];
    const bw = this.wrap.clientWidth, bh = this.wrap.clientHeight;
    if (bw < 2 || bh < 2) return;
    const s = Math.min(bw / aw, bh / ah);
    const cw = Math.max(1, Math.floor(aw * s)), ch = Math.max(1, Math.floor(ah * s));
    Object.assign(this.canvas.style, { left: `${(bw - cw) / 2}px`, top: `${(bh - ch) / 2}px` });
    this.renderer.setSize(cw, ch, true);
    this.camera.aspect = aw / ah;
    this.camera.updateProjectionMatrix();
    this.requestDraw();
  }

  requestDraw() {
    if (this.drawPending || !this.renderer) return;
    this.drawPending = true;
    requestAnimationFrame(() => {
      this.drawPending = false;
      for (const p of this.people) p.updateHandles();
      const sel = this.selected;
      for (const p of this.people) {
        for (const h of p.handles) {
          const on = sel && sel.person === p && sel.bone === h.userData.bone;
          h.material.color.set(on ? 0xffee00 : sel && sel.person === p ? 0xffffff : 0xaaaaaa);
          h.scale.setScalar(on ? 1.3 : 1);
        }
      }
      this.renderer.render(this.scene, this.camera);
    });
  }

  // ---- editing -----------------------------------------------------------------------------------------------
  pick(e) {
    const T = this.T;
    const r = this.canvas.getBoundingClientRect();
    const ndc = new T.Vector2(((e.clientX - r.left) / r.width) * 2 - 1, -((e.clientY - r.top) / r.height) * 2 + 1);
    this.raycaster.setFromCamera(ndc, this.camera);
    // handles first (they draw on top), in screen distance
    let best = null, bestD = 14;
    const v = new T.Vector3();
    for (const p of this.people) {
      for (const h of p.handles) {
        v.copy(h.position).project(this.camera);
        const d = Math.hypot((v.x - ndc.x) * r.width / 2, (v.y - ndc.y) * r.height / 2);
        if (v.z < 1 && d < bestD) { bestD = d; best = h; }
      }
    }
    if (best) return this.select(best.userData.person, best.userData.bone);
    const hit = this.raycaster.intersectObjects(this.people.map((p) => p.mesh), false)[0];
    if (hit) return this.select(hit.object.userData.person, "root");
    this.select(null, null);
  }

  select(person, bone) {
    this.selected = person ? { person, bone } : null;
    if (person) this.bodySel.value = person.body;
    this.attach();
    this.updateInfo();
    this.requestDraw();
  }

  attach() {
    const s = this.selected;
    if (!s) return this.tc.detach();
    if (this.mode === "move") {
      this.tc.setMode("translate");
      this.tc.setSpace("world");
      this.tc.attach(s.person.group);
    } else {
      this.tc.setMode("rotate");
      this.tc.setSpace("local");
      this.tc.attach(s.person.bones[s.person.idx[s.bone]]);
    }
  }

  toggleMode() {
    this.mode = this.mode === "rotate" ? "move" : "rotate";
    this.modeBtn.textContent = this.mode === "rotate" ? "Turn" : "Move";
    this.attach();
    this.updateInfo();
    this.requestDraw();
  }

  onObjectChange() {
    const s = this.selected;
    if (!s) return;
    if (this.mode === "rotate") {
      const i = s.person.idx[s.bone];
      s.person.readBone(i);
      s.person.updateProcedural();
    }
    this.requestDraw();
  }

  endDrag() {
    const s = this.selected;
    if (s && this.mode === "rotate") {
      s.person.rebalanceWrist(s.bone);
      s.person.updateProcedural();
    }
    this.changed();
    this.requestDraw();
  }

  resetPose() {
    const p = this.selected?.person ?? this.people[0];
    if (!p) return;
    this.pushUndo();
    p.setState({ rotations: {}, root_t: p.group.position.toArray() });
    this.changed();
    this.requestDraw();
  }

  // Swap left/right bone rotations and reflect them in the body's YZ plane (rig is mirror-symmetric in X).
  mirror() {
    const p = this.selected?.person ?? this.people[0];
    if (!p) return;
    this.pushUndo();
    const T = this.T;
    // world-space bone frames of the rest pose are mirror images; reflect the pose rotation in the local frame of
    // the counterpart: q' = conj_by_reflection(q) expressed through bind frames.
    p.group.updateMatrixWorld(true);
    const old = p.pose.map((q) => q.clone());
    const restW = this.restWorldQ(p);
    for (let i = 0; i < p.names.length; i++) {
      const n = p.names[i];
      const m = n.startsWith("l_") ? `r_${n.slice(2)}` : n.startsWith("r_") ? `l_${n.slice(2)}` : n;
      const j = p.idx[m];
      if (j === undefined) continue;
      // world delta of source bone j: D = Rj * Pj * Rj^-1 ; mirrored delta: reflect in X (x -> -x):
      // a rotation quaternion (x,y,z,w) reflects to (x,-y,-z,w)
      const D = restW[j].clone().multiply(old[j]).multiply(restW[j].clone().invert());
      const Dm = new T.Quaternion(D.x, -D.y, -D.z, D.w);
      p.pose[i].copy(restW[i].clone().invert().multiply(Dm).multiply(restW[i]));
    }
    p.pose.forEach((_, i) => p.applyBone(i));
    p.updateProcedural();
    p.group.position.x = -p.group.position.x;
    this.changed();
    this.requestDraw();
  }

  // World rotation of each bone in the rest pose (bind), the frame pose rotations are expressed in.
  restWorldQ(p) {
    const out = [];
    p.names.forEach((_, i) => {
      const par = p.bones[i].parent && p.bones[i].parent.isBone ? p.idx[p.bones[i].parent.name] : -1;
      out[i] = (par >= 0 ? out[par].clone() : new this.T.Quaternion()).multiply(p.bindQ[i]);
    });
    return out;
  }

  // A body type the server knows (unknown or empty: the default, as pose3d_editor.rig_for does).
  bodyOf(p) {
    return this.bodies.includes(p.body) ? p.body : this.bodies[0];
  }

  async setBody(body) {
    const p = this.selected?.person;
    if (!p || p.body === body) return;
    this.pushUndo();
    const i = this.people.indexOf(p);
    const st = this.syncState();
    st.people[i].body = body;
    await this.rebuild({ i, bone: this.selected.bone });
    this.changed();
  }

  async addPerson(body) {
    this.pushUndo();
    const st = this.syncState();
    const n = st.people.length;
    const x = n === 0 ? 0 : (n % 2 ? 1 : -1) * 0.75 * Math.ceil(n / 2);
    st.people.push({ body, rotations: {}, root_t: [x, 0, 0] });
    await this.rebuild({ i: n, bone: "root" });
    this.changed();
  }

  async deletePerson() {
    const p = this.selected?.person;
    if (!p) return;
    this.pushUndo();
    const i = this.people.indexOf(p);
    const st = this.syncState();
    st.people.splice(i, 1);
    await this.rebuild();
    this.changed();
  }

  toggleBig() {
    if (this.overlay) {
      this.root.append(this.panel);
      this.overlay.remove();
      this.overlay = null;
      this.bigBtn.textContent = "Big";
    } else {
      this.overlay = el("div", {}, {
        position: "fixed", left: "4vw", top: "4vh", width: "92vw", height: "92vh", zIndex: "10000",
        background: "var(--comfy-menu-bg, #222)", border: "1px solid #666", padding: "6px", boxSizing: "border-box",
      });
      this.overlay.append(this.panel);
      document.body.append(this.overlay);
      this.bigBtn.textContent = "Close";
    }
    requestAnimationFrame(() => this.layout());
  }

  updateInfo() {
    const s = this.selected;
    const t = this.targetSize();
    const who = s ? `person ${this.people.indexOf(s.person) + 1} (${s.person.body}) · ${CONTROL_NAME[s.bone]} · ` : "";
    const how = this.mode === "move" ? "drag the arrows to move the person"
      : "click a joint, drag the rings to turn it";
    this.info.textContent = `${who}${t.W}×${t.H}${sizeSource(t)}, ${this.people.length} people · ${how} · drag empty space to orbit, `
      + "right-drag to pan, wheel to zoom";
  }

  // Called on every canvas frame: follow a linked size that changed upstream (a Resolution Selector's ratio).
  poll() {
    if (!this.renderer || !this.laidOut) return;
    const { W, H } = this.targetSize();
    if (W === this.laidOut[0] && H === this.laidOut[1]) return;
    this.layout();
    this.updateInfo();
    requestAnimationFrame(() => this.changed({ edit: false }));
  }
}

app.registerExtension({
  name: "kludge.Pose3DEditor",

  getCustomWidgets() {
    return {
      [WIDGET_TYPE](node, inputName) {
        const editor = new Pose3DEditor(node);
        const widget = node.addDOMWidget(inputName, WIDGET_TYPE, editor.root, {
          getValue: () => editor.getValue(),
          setValue: (v) => editor.setValue(v),
          getMinHeight: () => 300,
          hideOnZoom: false,
        });
        editor.widget = widget;
        node.kludgePose3DEditor = editor;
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
    const editor = node.kludgePose3DEditor;
    if (!editor) return;
    for (const name of ["width", "height", "body_colors"]) {
      const w = node.widgets?.find((x) => x.name === name);
      if (!w) continue;
      const cb = w.callback;
      w.callback = function () {
        const r = cb?.apply(this, arguments);
        if (name === "body_colors") {
          const cols = editor.colors();
          editor.people.forEach((p, i) => p.setColor(cols[i % cols.length]));
          editor.requestDraw();
        } else {
          editor.layout();
          editor.changed({ edit: false });
        }
        return r;
      };
    }
    const onExecuted = node.onExecuted;
    node.onExecuted = function (msg) {
      const r = onExecuted?.apply(this, arguments);
      const d = msg?.dims; // the size the run got; used for linked inputs the editor cannot read
      if (Array.isArray(d) && d.length >= 2) editor.runDims = [Number(d[0]), Number(d[1])];
      editor.onExecuted(msg);
      editor.poll();
      return r;
    };
    watchLinkedSize(node, () => editor.poll());
    const onConnectionsChange = node.onConnectionsChange;
    node.onConnectionsChange = function () {
      const r = onConnectionsChange?.apply(this, arguments);
      editor.updateInputStatus();
      return r;
    };
    requestAnimationFrame(() => editor.updateInputStatus());  // links of a loaded workflow
    const [w, h] = node.size;
    node.setSize?.([Math.max(w, 400), Math.max(h, 660)]);
  },
});
