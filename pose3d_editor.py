"""3D Pose Editor: pose the MHR body in 3D inside the node, render it for the Anima 3D pose LLLite.

This pack's own code (MIT), written from scratch. The idea of a browser 3D pose editor for ControlNet comes from
ZhUyU1997/open-pose-editor (MIT); no code or asset of it is used here. The front end is `web/pose3d_editor.js`
(three.js, vendored in `web/vendor/three/`, MIT). The body is the MHR mesh `pose3d.py` already reads from an
installed ComfyUI_toyxyz_test_nodes / ComfyUI_RS_MultiCharacter_Sampler (Meta, Apache-2.0).

The editor poses the same rig the renderer uses, so the picture is what the editor shows. The widget value is JSON:
  {"version": 1, "width": W, "height": H,
   "camera": {"pos": [x, y, z], "target": [x, y, z], "fov": degrees (vertical)},
   "people": [{"body": "female" | "male",
               "rotations": {bone: [qx, qy, qz, qw], ...},   # applied after the bone's bind-local rotation
               "root_t": [x, y, z],                           # world offset of the whole body
               "keypoints": {"neck": [x, y, z], ...}}]}       # optional; used only when rotations is missing
World: metres, Y up, +X the body's left, +Z the body's front (rest pose faces the default camera).
A person given only 3D keypoints (COCO-18 names as in pose3d.KP) is fitted with pose3d.Poser.
"""
import json
import math
from pathlib import Path

import numpy as np
import torch

from .pose3d import ASSET_CANDIDATES, DEFAULT_COLORS, KP, Poser, _quat, get_rig, hex_rgb, render
from .pose_editor import draw_pose

BODIES = ("female", "male")
DEFAULT_CAMERA = {"pos": [0.0, 0.95, 3.4], "target": [0.0, 0.88, 0.0], "fov": 36.0}  # keep in step with the JS


def body_path(body):
    """MHR asset file for a body type (None: not installed). The female mesh is the one pose3d.py uses."""
    base = next((p for p in ASSET_CANDIDATES if p.is_file()), None)
    if base is not None and body == "male" and (base.parent / "mhr_male.json.gz").is_file():
        return base.parent / "mhr_male.json.gz"
    return base


def rig_for(body):
    p = body_path(body)
    # get_rig() (no path) is the cache entry OpenPose to 3D Body uses; share it for the default mesh
    return get_rig(str(p)) if p is not None and p.name == "mhr_male.json.gz" else get_rig()


def _register_routes():
    """GET /kludge/pose3d/mesh?body=female|male: the MHR asset file as is (gzip JSON) for the editor."""
    try:
        from aiohttp import web
        from server import PromptServer
    except Exception:  # imported outside ComfyUI (tests)
        return
    if getattr(PromptServer, "instance", None) is None:
        return

    @PromptServer.instance.routes.get("/kludge/pose3d/mesh")
    async def mesh(request):
        body = request.query.get("body", "female")
        p = body_path(body if body in BODIES else "female")
        if p is None:
            return web.Response(status=404, text="MHR body asset not found. Install ComfyUI_toyxyz_test_nodes or "
                                                 "ComfyUI_RS_MultiCharacter_Sampler.")
        # plain bytes; the editor gunzips them (a .gz FileResponse could be sent with Content-Encoding instead)
        return web.Response(body=p.read_bytes(), content_type="application/octet-stream",
                            headers={"Cache-Control": "no-cache"})


_register_routes()


def default_state(W=512, H=768):
    return {"version": 1, "width": W, "height": H, "camera": dict(DEFAULT_CAMERA),
            "people": [{"body": "female", "rotations": {}, "root_t": [0.0, 0.0, 0.0]}]}


def parse_state(text):
    s = json.loads(text) if isinstance(text, str) and text.strip() else (text or {})
    if not isinstance(s, dict):
        raise ValueError("3D pose value must be a JSON object")
    cam = {**DEFAULT_CAMERA, **(s.get("camera") or {})}
    cam = {"pos": [float(v) for v in cam["pos"]], "target": [float(v) for v in cam["target"]],
           "fov": float(cam["fov"])}
    people = [p for p in (s.get("people") or []) if isinstance(p, dict)]
    return cam, people


def pose_person(p):
    """One person dict -> (rig, globals g, skinned verts)."""
    body = p.get("body", "female")
    rig = rig_for(body if body in BODIES else "female")
    root_t = np.array(p.get("root_t") or [0.0, 0.0, 0.0], dtype=np.float64)
    rots = p.get("rotations")
    if rots is None and p.get("keypoints"):
        poser = Poser(rig)
        g = poser.fit({k: np.asarray(v, dtype=np.float64) for k, v in p["keypoints"].items() if k in KP})
    else:
        pose_r = np.tile(np.eye(3), (len(rig.names), 1, 1))
        for name, q in (rots or {}).items():
            i = rig.idx.get(name)
            if i is None or len(q) != 4:
                continue
            q = np.asarray(q, dtype=np.float64)
            n = np.linalg.norm(q)
            if n > 1e-9:
                pose_r[i] = _quat(q / n)
        g = rig.globals_(pose_r, root_t)
    return rig, g, rig.skin(g)


def project(points, cam, H, W):
    """World points (N,3) -> pixel (N,2) with the same camera as pose3d.render, and depth (N,)."""
    pos = np.asarray(cam["pos"], dtype=np.float64)
    fwd = np.asarray(cam["target"], dtype=np.float64) - pos
    fwd /= np.linalg.norm(fwd)
    right = np.cross(fwd, [0.0, 1.0, 0.0]); right /= np.linalg.norm(right)
    up = np.cross(right, fwd)
    rel = np.asarray(points, dtype=np.float64) - pos
    xc, yc, zc = rel @ right, rel @ up, rel @ fwd
    f = (H / 2) / math.tan(math.radians(cam["fov"]) / 2)
    return np.stack([W / 2 + f * xc / zc, H / 2 - f * yc / zc], 1), zc


def render_state(text, W, H, colors=DEFAULT_COLORS, outline_px=4.0, device="cpu"):
    """Returns (body render HxWx3 float, mask HxW float, openpose HxWx3 uint8, per-person 3D keypoints)."""
    cam, people = parse_state(text)
    if not people:
        raise ValueError("The 3D pose has no people. Add one in the editor.")
    cols = [hex_rgb(c.strip()) for c in colors.split(",") if c.strip()] or [hex_rgb("#d6a85f")]
    verts_all, faces_all, face_body, kps3d, kps2d = [], [], [], [], []
    nv = 0
    for j, p in enumerate(people):
        rig, g, v = pose_person(p)
        faces_all.append(rig.faces + nv); nv += len(v)
        verts_all.append(v)
        face_body.append(np.full(len(rig.faces), j))
        k3 = rig.keypoints3d(g, v)
        kps3d.append(k3)
        xy, z = project(np.nan_to_num(k3), cam, H, W)
        ok = np.isfinite(k3).all(1) & (z > 1e-3)
        kps2d.append(np.where(ok[:, None], xy, np.nan))
    img, fid = render(np.concatenate(verts_all), np.concatenate(faces_all), cam, H, W, outline_px=outline_px,
                      device=device, face_body=np.concatenate(face_body),
                      body_rgbs=[cols[j % len(cols)] for j in range(len(people))])
    mask = ((fid >= 0) & (fid < sum(len(f) for f in faces_all))).float()
    return img, mask, draw_pose(kps2d, W, H), kps3d


class KludgePose3DEditor:
    """Pose the MHR body in 3D in the node; outputs the 3D pose LLLite picture, its mask and an OpenPose picture."""

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "width": ("INT", {"default": 832, "min": 64, "max": 4096, "step": 8,
                              "tooltip": "Picture width. The editor's view keeps this aspect."}),
            "height": ("INT", {"default": 1216, "min": 64, "max": 4096, "step": 8,
                               "tooltip": "Picture height. The editor's view keeps this aspect."}),
            "body_colors": ("STRING", {"default": DEFAULT_COLORS,
                                       "tooltip": "Body colours, comma separated, one per person in the editor's "
                                                  "order. The outline uses the complementary colour."}),
            "outline_px": ("FLOAT", {"default": 4.0, "min": 0.0, "max": 16.0, "step": 0.5,
                                     "tooltip": "Outline width in output pixels. The outline_7000 LLLite was "
                                                "trained with 4."}),
            # Drawn by web/pose3d_editor.js; the value is the JSON described in this file's docstring.
            "pose3d": ("KLUDGE_POSE3D", {"default": json.dumps(default_state())}),
        }}

    RETURN_TYPES = ("IMAGE", "MASK", "IMAGE")
    RETURN_NAMES = ("image", "mask", "openpose")
    FUNCTION = "run"
    CATEGORY = "kludge"
    DESCRIPTION = ("Pose the MHR body in 3D inside the node (click a joint and turn the rings, orbit the camera) and "
                   "render it like the toyxyz 3D Pose Editor: shaded mesh on black with a 4 px complementary "
                   "outline, for the Anima 3D pose LLLite. Also outputs the body mask and the matching OpenPose "
                   "picture. Needs ComfyUI_toyxyz_test_nodes or ComfyUI_RS_MultiCharacter_Sampler installed for "
                   "the MHR mesh file.")

    def run(self, width, height, body_colors, outline_px, pose3d):
        img, mask, op, _ = render_state(pose3d, width, height, colors=body_colors, outline_px=outline_px)
        return (img.unsqueeze(0), mask.unsqueeze(0), torch.from_numpy(op).float().div(255.0).unsqueeze(0))
