// Anima SnapRef (kludge): workflows saved before the mode rename hold cs / char / style in the mode widgets. Show
// them under the new names when such a workflow is opened. The node accepts the old values too (VALIDATE_INPUTS in
// snapref.py), so this only changes what is shown and what is saved next.
// This pack's own code (MIT), using the ComfyUI frontend's public extension API (app.registerExtension, loadedGraphNode).

import { app } from "../../scripts/app.js";

const OLD = { cs: "Character & Style", char: "Character", style: "Style" };

app.registerExtension({
  name: "kludge.SnapRefModes",
  loadedGraphNode(node) {
    if (node.comfyClass !== "KludgeAnimaSnapRef") return;
    for (const w of node.widgets ?? []) {
      if (/^mode(_\d)?$/.test(w.name) && w.value in OLD) w.value = OLD[w.value];
    }
  },
});
