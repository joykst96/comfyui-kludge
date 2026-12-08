// Linked width / height for the pack's editors (Bounding Box Editor, Pose Editor, 3D Pose Editor).
// This pack's own code (MIT), written from scratch with the ComfyUI frontend's public graph API (node.inputs,
// graph.getLink / links, getNodeById, widgets). No extension is registered here; the editors import it.

// Python's round() (half to even), so Resolution Selector's size comes out as the node computes it.
export const pyRound = (v) => {
  const f = Math.floor(v), d = v - f;
  return d > 0.5 ? f + 1 : d < 0.5 ? f : (f % 2 === 0 ? f : f + 1);
};

// comfy_extras/nodes_resolution.py ResolutionSelector.execute; the ratio is the "W:H" at the start of the option.
export function resolutionSelector(node, slot) {
  const get = (n) => node.widgets?.find((w) => w.name === n)?.value;
  const m = /^(\d+):(\d+)/.exec(String(get("aspect_ratio") ?? ""));
  const mp = Number(get("megapixels")), mult = Number(get("multiple")) || 8;
  if (!m || !mp) return null;
  const [wr, hr] = [Number(m[1]), Number(m[2])];
  const scale = Math.sqrt((mp * 1024 * 1024) / (wr * hr));
  return pyRound(((slot === 0 ? wr : hr) * scale) / mult) * mult;
}

// Editors check the linked size on a shared timer (watchLinkedSize), not from onDrawForeground: Nodes 2.0 draws
// nodes as DOM and never calls onDrawForeground, and the legacy canvas skips it for nodes off screen.
const POLL_MS = 250;
const watched = new Set();
let timer = null;

// Calls poll() every POLL_MS while the node is in a graph; stops when the node is removed.
export function watchLinkedSize(node, poll) {
  const entry = { node, poll };
  watched.add(entry);
  timer ??= setInterval(() => {
    for (const e of watched) {
      if (!e.node.graph) continue; // not added yet (nodeCreated runs before the node joins a graph)
      try {
        e.poll();
      } catch (err) {
        console.warn("[kludge] linked size check failed", err);
      }
    }
    if (!watched.size) {
      clearInterval(timer);
      timer = null;
    }
  }, POLL_MS);
  const onRemoved = node.onRemoved;
  node.onRemoved = function () {
    watched.delete(entry);
    return onRemoved?.apply(this, arguments);
  };
}

// When the input `name` is linked: {value, from} (value null when it cannot be read before a run); else null.
export function linkedValue(node, name) {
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

// The picture size an editor should show: the width / height widgets, or, when those inputs are linked, the value
// the linked node gives (read from its widgets when it is a primitive, an Int node or Resolution Selector), else
// runDims (the size the last run got, [W, H]), else `current` (the size the editor already has).
// {W, H, from}: from is null (widgets), node titles, "last run" or "unknown".
export function targetSize(node, current, runDims) {
  const find = (n) => node.widgets?.find((w) => w.name === n);
  const ww = find("width"), hw = find("height");
  const out = { W: Number(ww?.value) || current.width, H: Number(hw?.value) || current.height, from: null };
  const lw = linkedValue(node, "width"), lh = linkedValue(node, "height");
  if (!lw && !lh) return out;
  const from = [];
  for (const [key, lv, i] of [["W", lw, 0], ["H", lh, 1]]) {
    if (!lv) continue;
    if (lv.value != null) { out[key] = lv.value; from.push(lv.from); } else if (runDims) {
      out[key] = runDims[i]; from.push("last run");
    } else { // keep the size the editor's value was saved with (the last known one)
      out[key] = key === "W" ? current.width : current.height; from.push("unknown");
    }
  }
  out.from = [...new Set(from)].join(", ");
  return out;
}

// The note an editor's status line adds for the size's source.
export const sizeSource = (t) => t.from === "unknown" ? " (linked size unknown: run once)" : t.from ? ` (from ${t.from})` : "";
