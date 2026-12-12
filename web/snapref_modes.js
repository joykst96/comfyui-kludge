// Anima SnapRef (kludge): open workflows saved by older versions of the node with their values in place.
// - Widget order: ComfyUI saves widget values by position. 0.1.10 put the widgets in a new order (main settings
//   and weight_1, settings for every picture, then weight and mode per further picture); older workflows hold one
//   of the LAYOUTS below, told apart by the number of values and where the one BOOLEAN (ref_in_uncond) sits. Their
//   values are put back by name.
// - Mode names: before 0.1.9 the mode widgets held cs / char / style. They are shown under the new names. The node
//   accepts the old values too (VALIDATE_INPUTS in snapref.py), so this only changes what is shown and saved next.
// This pack's own code (MIT), using the ComfyUI frontend's public extension API (app.registerExtension,
// beforeRegisterNodeDef, onConfigure).

import { app } from "../../scripts/app.js";

const NODE = "KludgeAnimaSnapRef";
const OLD_MODES = { cs: "Character & Style", char: "Character", style: "Style" };
const HEAD = ["adapter", "mode", "strength", "fidelity"];
const PER_PICTURE = ["weight_2", "mode_2", "weight_3", "mode_3", "weight_4", "mode_4", "weight_5", "mode_5", "weight_6",
                     "mode_6"];
const LAYOUTS = [
  // 0.1.0, 0.1.1 (21223ad)
  [...HEAD, "weight_1", "weight_2", "weight_3", "multi_layout", "ref_megapixels", "ref_caption", "ref_in_uncond"],
  // 0.1.2 (efff022, mode_2 / mode_3 put before ref_in_uncond)
  [...HEAD, "weight_1", "weight_2", "weight_3", "multi_layout", "ref_megapixels", "ref_caption", "mode_2", "mode_3",
   "ref_in_uncond"],
  // 0.1.3 - 0.1.9 (27ec4dd, pictures 4-6 appended)
  [...HEAD, "weight_1", "weight_2", "weight_3", "multi_layout", "ref_megapixels", "ref_caption", "mode_2", "mode_3",
   "ref_in_uncond", "weight_4", "weight_5", "weight_6", "mode_4", "mode_5", "mode_6"],
  // ccc20fb (never released; the first try at the 0.1.10 order)
  [...HEAD, "ref_in_uncond", "multi_layout", "ref_megapixels", "ref_caption", "weight_1", ...PER_PICTURE],
];
// The current order (snapref.py): HEAD, weight_1, ref_in_uncond, multi_layout, ref_megapixels, ref_caption,
// PER_PICTURE, two_characters (added after 0.2.1, at the end). No old layout has a BOOLEAN at this index. Widgets added later go at the end, so a longer list with
// the BOOLEAN here is the current order too.
const CURRENT_BOOLEAN_AT = HEAD.length + 1;

function oldLayout(values) {
  if (!Array.isArray(values) || typeof values[CURRENT_BOOLEAN_AT] === "boolean") return null;
  const names = LAYOUTS.find((l) => l.length === values.length && typeof values[l.indexOf("ref_in_uncond")] === "boolean");
  if (!names) {
    console.warn(`[kludge] ${NODE}: saved widget values in an unknown layout (${values.length} values), left as loaded`);
    return null;
  }
  return names;
}

app.registerExtension({
  name: "kludge.SnapRefWidgets",
  beforeRegisterNodeDef(nodeType, nodeData) {
    if (nodeData.name !== NODE) return;
    // defaults for the widgets an old layout lacks (the frontend has already put other values in them by position)
    const defaults = {};
    for (const group of [nodeData.input?.required, nodeData.input?.optional]) {
      for (const [name, [type, opts]] of Object.entries(group ?? {})) {
        if (opts && "default" in opts) defaults[name] = opts.default;
        else if (Array.isArray(type)) defaults[name] = type[0];
        else if (type === "COMBO" && Array.isArray(opts?.options)) defaults[name] = opts.options[0];
      }
    }
    const onConfigure = nodeType.prototype.onConfigure;
    nodeType.prototype.onConfigure = function (info) {
      const r = onConfigure?.apply(this, arguments);
      const byName = Object.fromEntries((this.widgets ?? []).map((w) => [w.name, w]));
      const names = oldLayout(info?.widgets_values);
      if (names) {
        for (const [name, w] of Object.entries(byName)) {
          const i = names.indexOf(name);
          if (i >= 0) w.value = info.widgets_values[i];
          else if (name in defaults) w.value = defaults[name];
        }
      }
      for (const w of this.widgets ?? []) {
        if (/^mode(_\d)?$/.test(w.name) && w.value in OLD_MODES) w.value = OLD_MODES[w.value];
      }
      return r;
    };
  },
});
