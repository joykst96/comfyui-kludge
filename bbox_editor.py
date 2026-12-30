"""Bounding Box Editor: draw layout boxes inside the node on the classic (LiteGraph) canvas.

This pack's own code (MIT), written from scratch. The front end is `web/bbox_editor.js` (plain canvas 2D and DOM
inputs, no libraries). Core Create Bounding Boxes draws its boxes with a widget that exists only in the Vue node mode
("Nodes 2.0"); this node gives the same outputs from an editor that also works on the classic canvas.

The outputs are made by core's own functions in comfy_extras/nodes_bounding_boxes.py (boxes_from_input,
boxes_to_regions, fractions_to_bbox_frame, build_elements, render_preview), called the way CreateBoundingBoxes.execute
calls them, so `bboxes` and `elements` have core's format and go where core's outputs go (MOSS-Image Layout Prompt,
SnapRef Moss Region). Nothing of that file is copied here; it is imported when the node runs.

Box JSON, the value of the `boxes` widget:
  {"width": W, "height": H,               # canvas size the pixels refer to
   "boxes": [{"x", "y", "width", "height",            # pixels, top-left origin
              "metadata": {"type": "obj" | "text", "desc": str, "text": str, "palette": [...]}}, ...]}
`boxes` is the same list core Create Bounding Boxes keeps in its `editor_state`, so either can be pasted into the
other (as core's JSON `bboxes` input, or here as a bare list). A bare list, core elements ({"bbox": [ymin, xmin, ymax,
xmax] on 0-1000, ...}) and core's [[box, ...]] frame are accepted as well and read with core's boxes_from_input
against the `width` / `height` widgets. When the JSON's width / height differ from the widgets, the boxes keep their
place as fractions of the canvas (the editor does the same when those widgets change). Box order is box number:
01 is the first box, as in core's preview and in `character_boxes` / `box_n`.
"""

import json
import logging

logger = logging.getLogger(__name__)


def _core():
    try:
        from comfy_extras import nodes_bounding_boxes as core
    except Exception as e:  # moved or renamed in a ComfyUI update
        raise RuntimeError("Bounding Box Editor needs ComfyUI's comfy_extras/nodes_bounding_boxes.py "
                           f"(Create Bounding Boxes) and could not import it: {e}. See https://github.com/joykst96/comfyui-kludge/blob/main/MAINTENANCE.md") from e
    missing = [n for n in ("boxes_from_input", "boxes_to_regions", "fractions_to_bbox_frame", "build_elements",
                           "render_preview", "_bg_from_image") if not hasattr(core, n)]
    if missing:
        raise RuntimeError("Bounding Box Editor: ComfyUI's nodes_bounding_boxes.py has changed "
                           f"({', '.join(missing)} missing). See https://github.com/joykst96/comfyui-kludge/blob/main/MAINTENANCE.md")
    return core


def parse_boxes(value, width, height):
    """Widget value -> (core box list in pixels, the canvas size those pixels refer to)."""
    core = _core()
    data = value
    if isinstance(value, str):
        text = value.strip()
        if not text:
            return [], width, height
        data = json.loads(text)
    if isinstance(data, dict) and "boxes" in data:
        W0 = int(data.get("width") or width)
        H0 = int(data.get("height") or height)
        return core.boxes_from_input(data.get("boxes") or [], W0, H0), W0, H0
    return core.boxes_from_input(data, width, height), width, height


class KludgeBoundingBoxEditor:
    """Draw boxes in the node; outputs core Create Bounding Boxes' preview, bboxes and elements."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "width": ("INT", {"default": 1024, "min": 64, "max": 16384, "step": 16,
                                  "tooltip": "Width of the canvas and of the pixel grid of the boxes. Changing it "
                                             "keeps the boxes in place as fractions of the canvas."}),
                "height": ("INT", {"default": 1024, "min": 64, "max": 16384, "step": 16,
                                   "tooltip": "Height of the canvas and of the pixel grid of the boxes."}),
                # Drawn by the editor in web/bbox_editor.js; the value is the box JSON (see this file's docstring).
                "boxes": ("KLUDGE_BBOXES", {"default": json.dumps({"width": 1024, "height": 1024, "boxes": []})}),
            },
            "optional": {
                "background": ("IMAGE", {"tooltip": "Shown behind the boxes in the preview, and in the editor "
                                                    "after a run."}),
            },
        }

    RETURN_TYPES = ("IMAGE", "BOUNDING_BOX", "ARRAY")
    RETURN_NAMES = ("preview", "bboxes", "elements")
    FUNCTION = "run"
    CATEGORY = "kludge"
    DESCRIPTION = ("Draw, move, resize and delete boxes inside the node, also on the classic canvas, and give each "
                   "a type (obj / text), a description and a text. Outputs the same preview, bboxes and elements "
                   "as core Create Bounding Boxes. Put the background first and the foreground last; the box "
                   "numbers (01, 02, ...) are the ones character_boxes and box_n use.")

    def run(self, width, height, boxes, background=None):
        core = _core()
        try:
            source, W0, H0 = parse_boxes(boxes, width, height)
        except ValueError as e:  # json.JSONDecodeError is a ValueError
            raise ValueError(f"Bounding Box Editor: the boxes value is not valid box JSON: {e}") from e
        if abs(W0 / H0 - width / height) > 0.01 * (width / height):
            # Boxes drawn on a canvas of another shape come out stretched (e.g. linked width / height the editor
            # could not read before a run). The editor takes the run's size afterwards.
            logger.warning("[Bounding Box Editor] the boxes were drawn on a %dx%d canvas but width / height are %dx%d; "
                           "they are stretched to the new shape. Check them in the editor and run again.",
                           W0, H0, width, height)
        # As CreateBoundingBoxes.execute with editor_state = source; fractions of the JSON's own canvas.
        regions = core.boxes_to_regions(source, W0, H0)
        preview = core.render_preview(regions, width, height, core._bg_from_image(background))
        ui = {"dims": [width, height]}
        if background is not None and len(background) > 0:
            import nodes
            saved = nodes.PreviewImage().save_images(background[:1], "kludge.bboxes.background")
            ui["background_images"] = saved["ui"]["images"]
        return {"ui": ui, "result": (preview, core.fractions_to_bbox_frame(regions, width, height),
                                     core.build_elements(regions))}
