"""3D Pose Editor: pose the MHR body in 3D inside the node, render it for the Anima 3D pose LLLite.

This pack's own code (MIT), written from scratch. The idea of a browser 3D pose editor for ControlNet comes from
ZhUyU1997/open-pose-editor (MIT); no code or asset of it is used here. The front end is `web/pose3d_editor.js`
(three.js, vendored in `web/vendor/three/`, MIT). The body is the MHR mesh `pose3d.py` already reads (Meta, Apache-2.0;
models/mhr, built by tools/make_mhr_assets.py).

The editor poses the same rig the renderer uses, so the picture is what the editor shows. The widget value is JSON:
  {"version": 1, "width": W, "height": H,
   "camera": {"pos": [x, y, z], "target": [x, y, z], "fov": degrees (vertical)},
   "people": [{"body": one of body_types() (female / male, or pose3d.BODY_TYPES),
               "rotations": {bone: [qx, qy, qz, qw], ...},   # applied after the bone's bind-local rotation
               "root_t": [x, y, z],                           # world offset of the whole body
               "keypoints": {"neck": [x, y, z], ...},         # optional; used only when rotations is missing
               "procedural": false}],                         # optional, editor only: see below
   # optional, editor only:
   "follow_input": true,       # false once the user edits while pose3d_in is connected (the input is then ignored)
                               # until "Load input"
   "home_camera": {...},       # camera of "Reset view" (default DEFAULT_CAMERA)
   "floor_y": 0.0}             # height of the editor's floor grid
World: metres, Y up, +X the body's left, +Z the body's front (rest pose faces the default camera).
A person given only 3D keypoints (COCO-18 names as in pose3d.KP) is fitted with pose3d.Poser.
The renderer takes the rotations of every bone as given. The editor fills in the twist bones from their source
bones (the MHR export's proceduralRotations) and writes them into rotations, unless the person has
"procedural": false: OpenPose to 3D Body poses without twist bones, so its people carry that flag and keep looking
exactly like its render.
"""
import json
import math
from pathlib import Path

import numpy as np
import torch

from .pose3d import ASSET_CANDIDATES, DEFAULT_COLORS, KP, Poser, _mat_to_quat, get_rig, hex_rgb, quat_pose, render
from .pose_editor import draw_pose

DEFAULT_CAMERA = {"pos": [0.0, 0.95, 3.4], "target": [0.0, 0.88, 0.0], "fov": 36.0}  # keep in step with the JS


# ---------------------------------------------------------------------------
# Bodies. When pose3d.py has body types (get_body / BODY_TYPES) they are used as they are; otherwise the
# female/male MHR files. The editor receives the Rig itself (below), so what it shows is what render() draws.

def body_types():
    from . import pose3d
    types = getattr(pose3d, "BODY_TYPES", None)
    if types and hasattr(pose3d, "get_body"):
        return tuple(types)
    base = next((p for p in ASSET_CANDIDATES if p.is_file()), None)
    return ("female", "male") if base is not None and (base.parent / "mhr_male.json.gz").is_file() else ("female",)


def rig_for(body):
    from . import pose3d
    types = body_types()
    body = body if body in types else types[0]
    if hasattr(pose3d, "get_body") and getattr(pose3d, "BODY_TYPES", None):
        return pose3d.get_body(body)
    if body == "male":
        base = next(p for p in ASSET_CANDIDATES if p.is_file())
        return get_rig(str(base.parent / "mhr_male.json.gz"))
    # get_rig() (no path) is the cache entry OpenPose to 3D Body uses; share it for the default mesh
    return get_rig()


_PROC = {}


def procedural_rotations(rig):
    """Twist-bone rules (proceduralRotations) of the MHR export the rig was read from, or the installed one."""
    import gzip
    path = getattr(rig, "path", None)
    path = Path(path) if path else next((p for p in ASSET_CANDIDATES if p.is_file()), None)
    if path not in _PROC:
        try:
            with gzip.open(path, "rt") as f:
                d = json.load(f)
            _PROC[path] = (d.get("names"), d.get("proceduralRotations") or [])
        except Exception:
            _PROC[path] = (None, [])
    names, proc = _PROC[path]
    if names != list(rig.names):  # a different skeleton: drop the rules rather than twist the wrong bones
        return []
    return proc


_MESH_GZ = {}


def mesh_payload(body):
    """gzip JSON of the rig the renderer uses for this body (bind pose)."""
    import gzip
    rig = rig_for(body)
    key = (body, id(rig))
    if key not in _MESH_GZ:
        d = {"body": body, "names": list(rig.names), "parents": [int(p) for p in rig.parents],
             "localTransforms": [{"position": [float(v) for v in t], "quaternion": _mat_to_quat(r), "scale": float(s)}
                                 for t, r, s in zip(rig.local_t, rig.local_r, rig.local_s)],
             "vertices": np.asarray(rig.verts, dtype=np.float32).ravel().tolist(),
             "faces": np.asarray(rig.faces).ravel().tolist(),
             "indices": np.asarray(rig.skin_idx).ravel().tolist(),
             "weights": np.asarray(rig.skin_w, dtype=np.float32).ravel().tolist(),
             "proceduralRotations": procedural_rotations(rig)}
        _MESH_GZ[key] = gzip.compress(json.dumps(d, separators=(",", ":")).encode(), 6)
    return _MESH_GZ[key]


def _register_routes():
    """GET /kludge/pose3d/bodies: body types. GET /kludge/pose3d/mesh?body=...: that body's rig as gzip JSON."""
    try:
        from aiohttp import web
        from server import PromptServer
    except Exception:  # imported outside ComfyUI (tests)
        return
    if getattr(PromptServer, "instance", None) is None:
        return

    @PromptServer.instance.routes.get("/kludge/pose3d/bodies")
    async def bodies(request):
        return web.json_response(list(body_types()))

    @PromptServer.instance.routes.get("/kludge/pose3d/mesh")
    async def mesh(request):
        try:
            data = mesh_payload(request.query.get("body", ""))
        except FileNotFoundError as e:
            return web.Response(status=404, text=str(e))
        # plain bytes; the editor gunzips them
        return web.Response(body=data, content_type="application/octet-stream", headers={"Cache-Control": "no-cache"})


_register_routes()


def default_state(W=512, H=768):
    return {"version": 1, "width": W, "height": H, "camera": dict(DEFAULT_CAMERA),
            "people": [{"body": body_types()[0], "rotations": {}, "root_t": [0.0, 0.0, 0.0]}]}


def parse_state(text):
    s = json.loads(text) if isinstance(text, str) and text.strip() else (text or {})
    if not isinstance(s, dict):
        raise ValueError("3D pose value must be a JSON object")
    cam = {**DEFAULT_CAMERA, **(s.get("camera") or {})}
    cam = {"pos": [float(v) for v in cam["pos"]], "target": [float(v) for v in cam["target"]],
           "fov": float(cam["fov"])}
    people = [p for p in (s.get("people") or []) if isinstance(p, dict)]
    return cam, people


def follows_input(text):
    """The editor value's mode: True (default) = a connected pose3d_in is rendered, False = the user edited."""
    try:
        s = json.loads(text) if isinstance(text, str) and text.strip() else {}
    except ValueError:
        return True
    return not (isinstance(s, dict) and s.get("follow_input") is False)


def pose_person(p):
    """One person dict -> (rig, globals g, skinned verts)."""
    rig = rig_for(p.get("body", ""))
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
            if np.linalg.norm(q) > 1e-9:
                pose_r[i] = quat_pose(q)
        g = rig.globals_(pose_r, root_t)
    return rig, g, rig.skin(g)


def project(points, cam, H, W):
    """World points (N,3) -> pixel (N,2) with the same camera as pose3d.render, and depth (N,)."""
    pos = np.asarray(cam["pos"], dtype=np.float64)
    fwd = np.asarray(cam["target"], dtype=np.float64) - pos
    fwd /= np.linalg.norm(fwd)
    right = np.cross(fwd, [0.0, 1.0, 0.0])
    right /= np.linalg.norm(right)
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
        faces_all.append(rig.faces + nv)
        nv += len(v)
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
        }, "optional": {
            "pose3d_in": ("STRING", {"forceInput": True,
                                     "tooltip": "A 3D pose to start from, e.g. OpenPose to 3D Body's pose3d. While the "
                                                "editor follows the input, each run renders it (at its own size) and "
                                                "shows it in the editor. 'Load input' runs only the nodes "
                                                "feeding this input and shows their pose now. Editing switches to "
                                                "your own pose; 'Load input' goes back."}),
        }}

    RETURN_TYPES = ("IMAGE", "MASK", "IMAGE")
    RETURN_NAMES = ("image", "mask", "openpose")
    FUNCTION = "run"
    CATEGORY = "kludge"
    DESCRIPTION = ("Pose the MHR body in 3D inside the node (click a joint and turn the rings, orbit the camera) and "
                   "render it like the toyxyz 3D Pose Editor: shaded mesh on black with a 4 px complementary "
                   "outline, for the Anima 3D pose LLLite. Also outputs the body mask and the matching OpenPose "
                   "picture. Needs the MHR body files in models/mhr (see the pack's README).")

    def run(self, width, height, body_colors, outline_px, pose3d, pose3d_in=None):
        text, W, H = pose3d, width, height
        has_in = isinstance(pose3d_in, str) and pose3d_in.strip() != ""
        if has_in and follows_input(pose3d):
            # the input's own size: its camera was set up for that frame (the editor copies it to width/height)
            s = json.loads(pose3d_in)
            text, W, H = pose3d_in, int(s.get("width") or width), int(s.get("height") or height)
        img, mask, op, _ = render_state(text, W, H, colors=body_colors, outline_px=outline_px)
        out = (img.unsqueeze(0), mask.unsqueeze(0), torch.from_numpy(op).float().div(255.0).unsqueeze(0))
        # dims: the size this run rendered, for the editor when width / height come from a node it cannot read
        ui = {"dims": [W, H]}
        if has_in:
            # the editor shows the input it got while it follows ("Load input" fetches it without a full run)
            ui["pose3d_in"] = [pose3d_in]
        return {"ui": ui, "result": out}
