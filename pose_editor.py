"""Pose Editor: a COCO-18 OpenPose skeleton edited inside the node, drawn here as an IMAGE.

This pack's own code (MIT), written from scratch. The front end is `web/pose_editor.js` (plain canvas 2D, no
libraries). The editor stores the pose as JSON in the `pose` widget; this file draws the picture from that JSON, so
nothing is uploaded for the pose and an API prompt gives the same picture as the editor.

Pose JSON:
  {"width": W, "height": H,                 # canvas size the coordinates refer to
   "people": [[[x, y, v] or null, ...18], ...],  # pixels; v = 0 hides a joint (kept for the editor)
   "body": "female" | "male" | "child",      # editor only: the preset for + Person and Reset
   "background": {"filename", "subfolder", "type"} or null,   # editor only, not drawn
   "background_opacity": 0..1}              # editor only
If the `width` / `height` widgets differ from the JSON's size, the pose is scaled uniformly to fit and centered
(the editor does the same when those widgets change).

The drawing follows the controlnet_aux convention: limbs as filled ellipses (half-width 4 px) in 0.6 x the limb
color, then the joints as discs (radius 4 px) in the full keypoint color on top. Nothing is antialiased, so every
keypoint disc has its exact color, which is what OpenPose to 3D Body (`pose3d.decode_openpose`) looks for.
"""

import json
import math

import numpy as np
import torch

# COCO-18: nose, neck, r_sho, r_elb, r_wri, l_sho, l_elb, l_wri, r_hip, r_knee, r_ank, l_hip, l_knee, l_ank,
# r_eye, l_eye, r_ear, l_ear ("r" is the person's right, the left side of the picture when facing the camera)
COLORS = [(255, 0, 0), (255, 85, 0), (255, 170, 0), (255, 255, 0), (170, 255, 0), (85, 255, 0), (0, 255, 0),
          (0, 255, 85), (0, 255, 170), (0, 255, 255), (0, 170, 255), (0, 85, 255), (0, 0, 255), (85, 0, 255),
          (170, 0, 255), (255, 0, 255), (255, 0, 170), (255, 0, 85)]
# OpenPose limb order; limb i is drawn in COLORS[i]
LIMBS = [(1, 2), (1, 5), (2, 3), (3, 4), (5, 6), (6, 7), (1, 8), (8, 9), (9, 10), (1, 11), (11, 12), (12, 13),
         (1, 0), (0, 14), (14, 16), (0, 15), (15, 17)]

# Body presets for new people: x from the body's center line, y down from the top of the head, both in units
# of the body's height (head top to sole). "female" is OpenPose to 3D Body's default body (pose3d.get_body("female"),
# the slim one) seen from the front (bone lengths at their full 3D length, arms hanging instead of its A-pose), so it
# lifts to a straight, unrotated body. "male": wider shoulders, longer arms, smaller head. "child": about 5 heads
# tall, short limbs; 3D Body's "male" and "child" bodies have their bones fitted to these two.
# Keep in step with BODIES in web/pose_editor.js.
BODIES = {
    "female": [(0.0, 0.079), (0.0, 0.165), (-0.093, 0.179), (-0.139, 0.32), (-0.161, 0.475), (0.093, 0.179),
               (0.139, 0.32), (0.161, 0.475), (-0.047, 0.475), (-0.077, 0.716), (-0.106, 0.958), (0.047, 0.475),
               (0.077, 0.716), (0.106, 0.958), (-0.018, 0.06), (0.018, 0.06), (-0.045, 0.075), (0.045, 0.075)],
    "male": [(0.0, 0.079), (0.0, 0.159), (-0.125, 0.173), (-0.168, 0.322), (-0.187, 0.478), (0.125, 0.173),
             (0.168, 0.322), (0.187, 0.478), (-0.046, 0.471), (-0.075, 0.715), (-0.105, 0.958), (0.046, 0.471),
             (0.075, 0.715), (0.105, 0.958), (-0.017, 0.061), (0.017, 0.061), (-0.041, 0.075), (0.041, 0.075)],
    "child": [(0.0, 0.13), (0.0, 0.215), (-0.08, 0.227), (-0.116, 0.352), (-0.133, 0.471), (0.08, 0.227),
              (0.116, 0.352), (0.133, 0.471), (-0.044, 0.502), (-0.07, 0.715), (-0.096, 0.936), (0.044, 0.502),
              (0.07, 0.715), (0.096, 0.936), (-0.028, 0.11), (0.028, 0.11), (-0.065, 0.125), (0.065, 0.125)],
}
DEFAULT_BODY = "female"


def template_person(W, H, body=DEFAULT_BODY, cx=None):
    """A preset person standing on a W x H canvas, 85% of the height (or what the width allows)."""
    h = min(0.85 * H, 2.2 * W)
    top = (H - h) / 2
    cx = W / 2 if cx is None else cx
    return [[round(cx + x * h, 1), round(top + y * h, 1), 1] for x, y in BODIES.get(body, BODIES[DEFAULT_BODY])]


def default_pose(W=512, H=768):
    return {"width": W, "height": H, "people": [template_person(W, H)], "body": DEFAULT_BODY, "background": None,
            "background_opacity": 0.5}


def fit_point(x, y, W0, H0, W, H):
    """Map a point from a W0 x H0 canvas to W x H: uniform scale, centered (same as fitPoint in the editor)."""
    s = min(W / W0, H / H0)
    return (x - W0 / 2) * s + W / 2, (y - H0 / 2) * s + H / 2


def parse_pose(text, W, H):
    """Pose JSON -> list of (18, 2) float arrays in W x H pixels, NaN for missing or hidden joints."""
    data = json.loads(text) if text and text.strip() else default_pose(W, H)
    if isinstance(data, list):  # a bare list of people
        data = {"width": W, "height": H, "people": data}
    W0 = float(data.get("width") or W)
    H0 = float(data.get("height") or H)
    people = []
    for person in data.get("people") or []:
        kp = np.full((18, 2), np.nan)
        for k, p in enumerate(person[:18]):
            if p is None or len(p) < 2 or (len(p) > 2 and not p[2]):
                continue
            kp[k] = fit_point(float(p[0]), float(p[1]), W0, H0, W, H)
        people.append(kp)
    return people


def _paint(canvas, x0, x1, y0, y1, inside, color):
    """Set the pixels of canvas[y0:y1, x0:x1] where inside(px, py) holds; pixel (i, j) has its center at
    (i + 0.5, j + 0.5)."""
    H, W = canvas.shape[:2]
    x0, y0 = max(int(math.floor(x0)), 0), max(int(math.floor(y0)), 0)
    x1, y1 = min(int(math.ceil(x1)) + 1, W), min(int(math.ceil(y1)) + 1, H)
    if x0 >= x1 or y0 >= y1:
        return
    py, px = np.mgrid[y0:y1, x0:x1].astype(np.float64) + 0.5
    m = inside(px, py)
    canvas[y0:y1, x0:x1][m] = color


def draw_pose(people, W, H, stick=4.0, radius=4.0):
    """people: list of (18, 2) arrays (NaN = missing). Returns an H x W x 3 uint8 OpenPose picture."""
    canvas = np.zeros((H, W, 3), np.uint8)
    for kp in people:
        for li, (a, b) in enumerate(LIMBS):
            if np.isnan(kp[[a, b]]).any():
                continue
            (xa, ya), (xb, yb) = kp[a], kp[b]
            mx, my = (xa + xb) / 2, (ya + yb) / 2
            half = max(math.hypot(xb - xa, yb - ya) / 2, 1e-6)
            c, s = (xb - xa) / (2 * half), (yb - ya) / (2 * half)
            r = half + stick

            def inside(px, py, mx=mx, my=my, c=c, s=s, half=half):
                u = (px - mx) * c + (py - my) * s
                v = -(px - mx) * s + (py - my) * c
                return (u / half) ** 2 + (v / stick) ** 2 <= 1.0

            _paint(canvas, mx - r, mx + r, my - r, my + r, inside, [int(ch * 0.6) for ch in COLORS[li]])
    for kp in people:
        for k in range(18):
            if np.isnan(kp[k]).any():
                continue
            x, y = kp[k]

            def inside(px, py, x=x, y=y):
                return (px - x) ** 2 + (py - y) ** 2 <= radius * radius

            _paint(canvas, x - radius, x + radius, y - radius, y + radius, inside, COLORS[k])
    return canvas


class KludgePoseEditor:
    """Edit an OpenPose skeleton in the node; outputs the standard-color OpenPose picture."""

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "width": ("INT", {"default": 512, "min": 64, "max": 4096, "step": 8,
                              "tooltip": "Picture width. Changing it scales the pose to fit."}),
            "height": ("INT", {"default": 768, "min": 64, "max": 4096, "step": 8,
                               "tooltip": "Picture height. Changing it scales the pose to fit."}),
            # Drawn by the editor in web/pose_editor.js; the value is the pose JSON (see this file's docstring).
            "pose": ("KLUDGE_POSE", {"default": json.dumps(default_pose())}),
        }}

    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("openpose",)
    FUNCTION = "run"
    CATEGORY = "kludge"
    DESCRIPTION = ("Drag the joints of a COCO-18 skeleton in the node (several people, undo, a background picture to "
                   "trace over). Outputs a controlnet_aux-colored OpenPose picture on black, which OpenPose to 3D "
                   "Body and OpenPose ControlNets read.")

    def run(self, width, height, pose):
        people = parse_pose(pose, width, height)
        img = draw_pose(people, width, height)
        # dims: the size this run got, for the editor when width / height come from a node it cannot read
        return {"ui": {"dims": [width, height]}, "result": (torch.from_numpy(img).float().div(255.0).unsqueeze(0),)}
