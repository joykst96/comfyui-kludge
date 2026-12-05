"""OpenPose image -> posed 3D body render for the Anima 3D pose LLLite.

The body is the MHR (Momentum Human Rig, Meta, Apache-2.0) LOD1 mesh. This file contains no mesh data: it reads
models/mhr/mhr_body.json.gz, which tools/make_mhr_assets.py builds from Meta's release zips. An installed
ComfyUI_toyxyz_test_nodes or ComfyUI_RS_MultiCharacter_Sampler (whose editors ship the same mesh) is used instead
when that file is missing. Skinning, OpenPose decoding, 2D->3D lifting, rasterizing and shading are written
here from scratch (MIT).
"""
import colorsys
import copy
import gzip
import json
import logging
import math
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch

# ---------------------------------------------------------------------------
# MHR asset

_NODES = Path(__file__).resolve().parent.parent
ASSET_FILE = "mhr_body.json.gz"


def _model_dirs():
    """ComfyUI's models/mhr folders (extra_model_paths.yaml can add more under the key `mhr`)."""
    try:
        import folder_paths
    except Exception:  # imported outside ComfyUI (tests)
        return [_NODES.parent / "models" / "mhr"]
    if "mhr" not in folder_paths.folder_names_and_paths:
        folder_paths.add_model_folder_path("mhr", str(Path(folder_paths.models_dir) / "mhr"))
    return [Path(p) for p in folder_paths.get_folder_paths("mhr")]


ASSET_CANDIDATES = [d / ASSET_FILE for d in _model_dirs()] + [
    _NODES / "ComfyUI_toyxyz_test_nodes" / "web" / "vendor" / "pose3d" / "mhr_female.json.gz",
    _NODES / "ComfyUI_RS_MultiCharacter_Sampler" / "web" / "pose3d" / "mhr-body.json.gz",
]

# OpenPose COCO-18 order
KP = ["nose", "neck", "r_sho", "r_elb", "r_wri", "l_sho", "l_elb", "l_wri", "r_hip", "r_knee", "r_ank",
      "l_hip", "l_knee", "l_ank", "r_eye", "l_eye", "r_ear", "l_ear"]
# keypoint -> rig bone whose head position is the keypoint (same choice as the toyxyz editor's OpenPose output)
KP_BONE = {"neck": "c_neck", "r_sho": "r_uparm", "r_elb": "r_lowarm", "r_wri": "r_wrist", "l_sho": "l_uparm",
           "l_elb": "l_lowarm", "l_wri": "l_wrist", "r_hip": "r_upleg", "r_knee": "r_lowleg", "r_ank": "r_foot",
           "l_hip": "l_upleg", "l_knee": "l_lowleg", "l_ank": "l_foot"}
LIMBS = [(1, 2), (2, 3), (3, 4), (1, 5), (5, 6), (6, 7), (1, 8), (8, 9), (9, 10), (1, 11), (11, 12), (12, 13),
         (1, 0), (0, 14), (14, 16), (0, 15), (15, 17)]


def _quat(q):
    x, y, z, w = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def _mat_to_quat(m):
    """Rotation matrix -> quaternion [x, y, z, w] (inverse of _quat)."""
    t = np.trace(m)
    if t > 0:
        s = math.sqrt(t + 1.0) * 2
        q = [(m[2, 1] - m[1, 2]) / s, (m[0, 2] - m[2, 0]) / s, (m[1, 0] - m[0, 1]) / s, 0.25 * s]
    else:
        i = int(np.argmax(np.diag(m)))
        j, k = (i + 1) % 3, (i + 2) % 3
        s = math.sqrt(1.0 + m[i, i] - m[j, j] - m[k, k]) * 2
        q = [0.0, 0.0, 0.0, (m[k, j] - m[j, k]) / s]
        q[i] = 0.25 * s
        q[j] = (m[j, i] + m[i, j]) / s
        q[k] = (m[k, i] + m[i, k]) / s
    q = np.asarray(q)
    return (q / np.linalg.norm(q)).tolist()


class Rig:
    def __init__(self, path=None):
        path = Path(path) if path else next((p for p in ASSET_CANDIDATES if p.is_file()), None)
        if path is None:
            raise FileNotFoundError("MHR body file not found. Put mhr-assets-v1-common.zip and mhr-assets-v1-lod1.zip "
                                    "from https://github.com/facebookresearch/MHR/releases/tag/v1.2.2 in models/mhr "
                                    "and run comfyui-kludge/tools/make_mhr_assets.py on that folder (see README). "
                                    "Looked for: " + ", ".join(str(p) for p in ASSET_CANDIDATES))
        with gzip.open(path, "rt") as f:
            d = json.load(f)
        self.path = path
        self.names = d["names"]
        self.idx = {n: i for i, n in enumerate(self.names)}
        self.parents = np.array(d["parents"])
        n = len(self.names)
        self.local_t = np.array([t["position"] for t in d["localTransforms"]], dtype=np.float64)
        self.local_r = np.stack([_quat(t["quaternion"]) for t in d["localTransforms"]])
        self.local_s = np.array([t.get("scale", 1.0) for t in d["localTransforms"]], dtype=np.float64)
        self.verts = np.array(d["vertices"], dtype=np.float64).reshape(-1, 3)
        self.faces = np.array(d["faces"], dtype=np.int64).reshape(-1, 3)
        k = len(d["indices"]) // len(self.verts)
        self.skin_idx = np.array(d["indices"], dtype=np.int64).reshape(-1, k)
        self.skin_w = np.array(d["weights"], dtype=np.float64).reshape(-1, k)
        self.shape = d.get("shape")   # identity coefficients of this mesh (MHR.identity45.v1), None if absent
        self.landmarks = {}
        for name, lm in (d.get("openpose", {}).get("landmarks", {}) or {}).items():
            vi = np.array([v[0] for v in lm["vertices"]])
            vw = np.array([v[1] for v in lm["vertices"]])
            self.landmarks[name] = (vi, vw / vw.sum())
        assert all(p < i for i, p in enumerate(self.parents)), "parents must come first"
        self.bind = self.globals_(np.tile(np.eye(3), (n, 1, 1)))
        self.bind_inv = np.linalg.inv(self.bind)

    def globals_(self, pose_r, root_t=None):
        """pose_r: (n,3,3) rotation applied after each bone's bind-local rotation."""
        n = len(self.names)
        g = np.zeros((n, 4, 4))
        for i in range(n):
            m = np.eye(4)
            m[:3, :3] = self.local_r[i] @ pose_r[i] * self.local_s[i]
            m[:3, 3] = self.local_t[i]
            p = self.parents[i]
            g[i] = m if p < 0 else g[p] @ m
        if root_t is not None:
            g[:, :3, 3] += root_t
        return g

    def skin(self, g):
        mats = g @ self.bind_inv                      # (n,4,4)
        m = mats[self.skin_idx]                       # (V,k,4,4)
        m = (m * self.skin_w[..., None, None]).sum(1)  # (V,4,4)
        return np.einsum("vij,vj->vi", m[:, :3, :3], self.verts) + m[:, :3, 3]

    def keypoints3d(self, g, verts):
        """OpenPose-18 3D positions of the posed body (NaN if unavailable)."""
        out = np.full((18, 3), np.nan)
        for k, b in KP_BONE.items():
            out[KP.index(k)] = g[self.idx[b], :3, 3]
        lm = {"nose": "nose", "r_eye": "right_eye", "l_eye": "left_eye", "r_ear": "right_ear", "l_ear": "left_ear"}
        for k, name in lm.items():
            if name in self.landmarks:
                vi, vw = self.landmarks[name]
                out[KP.index(k)] = (verts[vi] * vw[:, None]).sum(0)
        return out


    def variant(self, verts, local_t):
        """Same rig with another rest surface and bone offsets (rotations, skinning and topology shared)."""
        r = copy.copy(self)
        r.verts = verts
        r.local_t = local_t
        r.bind = r.globals_(np.tile(np.eye(3), (len(r.names), 1, 1)))
        r.bind_inv = np.linalg.inv(r.bind)
        return r


@lru_cache(maxsize=2)
def get_rig(path=None):
    return Rig(path)


# ---------------------------------------------------------------------------
# Body types
#
# A body is the MHR mesh with its 20 body identity coefficients replaced (MHR's own shape space, read from
# mhr_identity45.bin.gz next to the mesh) and, where the proportions differ, bone groups scaled. Identity
# coefficients never change bone lengths, so the male and child skeletons come from the bone scaling.
# Coefficients: c0 weight, c1 female (+) / male (-), c2 muscle; the rest are small corrections fitted to
# measured targets (waist, belly and chest depth, hips). Bone scales of "male" and "child" are fitted so the
# Pose Editor presets of the same name (pose_editor.BODIES) lift to a straight body.
# Bone scales: (length, thickness) along each limb; torso = (width, height, depth); head, hand, foot uniform.

BODY_TYPES = {
    "female": dict(  # slim: flat belly, narrow waist and shoulders
        coef=[-2.113, 1.071, 0.225, -2.005, -2.271, 1.141, 0.852, -0.198, -0.848, 0.721,
              0.067, 1.115, 0.714, -0.001, 0.685, 0.098, 0.07, 0.777, 0.017, 0.033],
        bones=dict(clav=(0.88, 0.95))),
    "mhr": dict(coef=[0.0] * 20, bones=None),  # MHR's neutral body (all identity coefficients 0)
    "male": dict(
        coef=[-1.4, -1.6, 0.155, -0.087, 0.045, -0.055, -0.099, 0.046, 0.112, 0.179,
              0.017, 0.25, -0.125, -0.059, -0.054, -0.012, -0.066, -0.041, -0.047, 0.01],
        bones=dict(head=0.898, neck=(0.915, 0.915), torso=(0.939, 0.974, 0.967), clav=(1.242, 1.0),
                   uparm=(1.011, 1.0), lowarm=(0.975, 0.975), hand=1.024, upleg=(0.982, 0.982),
                   lowleg=(0.98, 0.98), foot=1.0)),
    "child": dict(  # about 5 heads tall
        coef=[-1.0, -0.2, -0.009, -0.131, 0.023, -0.054, -0.04, 0.029, 0.041, 0.113,
              0.028, 0.199, -0.087, 0.032, -0.048, -0.055, -0.046, -0.047, -0.046, -0.027],
        bones=dict(head=0.931, neck=(0.448, 0.502), torso=(0.576, 0.575, 0.593), clav=(0.471, 0.528),
                   uparm=(0.544, 0.609), lowarm=(0.479, 0.536), hand=0.503, upleg=(0.55, 0.616),
                   lowleg=(0.571, 0.64), foot=0.56)),
}
DEFAULT_BODY = "female"
BASIS_FILE = "mhr_identity45.bin.gz"
_N_BODY_COEF = 20   # identity components 0-19 shape the body; 20-39 the head, 40-44 the hands (left unchanged)

# limb bone -> the child bone that gives its direction
_LIMB_END = {"l_upleg": "l_lowleg", "l_lowleg": "l_foot", "r_upleg": "r_lowleg", "r_lowleg": "r_foot",
             "l_clavicle": "l_uparm", "l_uparm": "l_lowarm", "l_lowarm": "l_wrist_twist",
             "r_clavicle": "r_uparm", "r_uparm": "r_lowarm", "r_lowarm": "r_wrist_twist", "c_neck": "c_head"}


def _bone_groups(rig):
    """bone index -> (scale group, limb bone whose direction it scales along or None)."""
    out = {}
    for i, n in enumerate(rig.names):
        p = rig.parents[i]
        pg = out[p] if p >= 0 else ("none", None)
        s = n[2:] if n[:2] in ("l_", "r_", "c_") else n
        if p < 0:
            g = ("none", None)
        elif n == "root" or n.startswith("c_spine"):
            g = ("torso", None)
        elif n == "c_neck" or n.startswith("c_neck_twist"):
            g = ("neck", "c_neck")
        elif n == "c_head" or pg[0] == "head":
            g = ("head", None)
        elif s.startswith(("clavicle", "uparm", "lowarm", "upleg", "lowleg")):
            key = s.split("_")[0]
            g = ("clav" if key == "clavicle" else key, n[:2] + key)
        elif s.startswith("wrist") or pg[0] == "hand":
            g = ("hand", None)
        elif s == "foot" or pg[0] == "foot":
            g = ("foot", None)
        else:
            g = pg
        out[i] = g
    return out


def _scale_bones(rig, verts, spec):
    """Scale bone groups of the rest (bind) body. Each bone maps its region by a linear scale about its head,
    the heads move with their parents' scales. Returns (verts, local_t)."""
    groups = _bone_groups(rig)
    head = rig.bind[:, :3, 3]
    n = len(rig.names)
    M = np.tile(np.eye(3), (n, 1, 1))
    for i in range(n):
        g, limb = groups[i]
        if g == "none" or g not in spec:
            continue
        val = spec[g]
        if g == "torso":
            M[i] = np.diag(val)
        elif limb is not None:
            length, thick = val
            u = head[rig.idx[_LIMB_END[limb]]] - head[rig.idx[limb]]
            u /= np.linalg.norm(u)
            M[i] = thick * np.eye(3) + (length - thick) * np.outer(u, u)
        else:
            M[i] = np.eye(3) * val
    new_head = head.copy()
    for i in range(n):
        p = rig.parents[i]
        if p >= 0:
            new_head[i] = new_head[p] + M[p] @ (head[i] - head[p])
    out = np.zeros_like(verts)
    for k in range(rig.skin_idx.shape[1]):
        b, w = rig.skin_idx[:, k], rig.skin_w[:, k]
        out += w[:, None] * (new_head[b] + np.einsum("vij,vj->vi", M[b], verts - head[b]))
    local_t = rig.local_t.copy()
    for i in range(n):
        p = rig.parents[i]
        if p >= 0:
            local_t[i] = rig.bind[p, :3, :3].T @ (new_head[i] - new_head[p]) / rig.local_s[p]
    return out, local_t


@lru_cache(maxsize=1)
def _identity_basis(path):
    with gzip.open(path, "rb") as f:
        return np.frombuffer(f.read(), dtype="<f4").astype(np.float64)


@lru_cache(maxsize=8)
def get_body(body_type=DEFAULT_BODY):
    """Rig for a body type (see BODY_TYPES)."""
    if body_type not in BODY_TYPES:
        raise ValueError(f"Unknown body type {body_type!r}. Choose one of: {', '.join(BODY_TYPES)}")
    base = get_rig()
    spec = BODY_TYPES[body_type]
    if spec["coef"] is None and spec["bones"] is None:
        return base
    verts, local_t = base.verts, base.local_t
    basis_path = base.path.parent / BASIS_FILE
    if spec["coef"] is not None and not (basis_path.is_file() and (base.shape or {}).get("coefficients")):
        logging.warning("[kludge] OpenPose to 3D Body: body type %r keeps the mesh's own shape (needs %s and a mesh "
                        "with shape coefficients, as make_mhr_assets.py writes; found %s). Bone lengths still "
                        "follow the type.", body_type, BASIS_FILE, base.path)
    elif spec["coef"] is not None:
        B = _identity_basis(str(basis_path)).reshape(-1, len(verts), 3)
        delta = np.zeros(len(B))
        delta[:_N_BODY_COEF] = np.asarray(spec["coef"], dtype=np.float64)
        delta[:_N_BODY_COEF] -= np.asarray(base.shape["coefficients"][:_N_BODY_COEF], dtype=np.float64)
        verts = verts + np.einsum("c,cvd->vd", delta, B)
    if spec["bones"] is not None:
        verts, local_t = _scale_bones(base, verts, spec["bones"])
        # keep the soles on the same floor height
        dy = verts[:, 1].min() - base.verts[:, 1].min()
        verts = verts - np.array([0.0, dy, 0.0])
        for i, p in enumerate(base.parents):
            if p >= 0 and base.parents[p] < 0:
                local_t[i] = local_t[i] - base.bind[p, :3, :3].T @ np.array([0.0, dy, 0.0])
    return base.variant(verts, local_t)


# ---------------------------------------------------------------------------
# Rasterizer (torch, exact coverage test on pixel centres, inverse-depth buffer)
#
# Each pixel keeps max(key) over the faces covering it, key = quantized inverse depth << _FID_BITS | face id,
# in one int64. One body is 36,874 faces plus about half as many outline (hull) faces, so the face id needs
# far more than 17 bits once there are 3 people (17 bits wrapped ids into other bodies' faces: smeared
# colors from the 3rd/4th person on). 23 bits hold ~8.4M faces (about 150 people); the depth keeps 40 bits:
# steps of 2^-36 in 1/z (1e-9 m at 5 m), and depths down to 1/16 m before the clamp.
_FID_BITS = 23
_Z_SCALE = 2 ** 36
_Z_MAX = 2 ** (63 - _FID_BITS) - 1


def _rasterize(xy, z, faces, H, W, device):
    """xy (V,2) pixel coords, z (V,) positive depth. Returns face id per pixel (-1 none)."""
    if len(faces) >= 1 << _FID_BITS:
        raise ValueError(f"too many faces to rasterize at once ({len(faces)}); at most {(1 << _FID_BITS) - 1}")
    tri = xy[faces]                                   # (F,3,2)
    tz = z[faces]
    x0 = tri[..., 0].min(1).values.floor().clamp(0, W - 1).long()
    x1 = tri[..., 0].max(1).values.ceil().clamp(0, W - 1).long()
    y0 = tri[..., 1].min(1).values.floor().clamp(0, H - 1).long()
    y1 = tri[..., 1].max(1).values.ceil().clamp(0, H - 1).long()
    valid = (tri[..., 0].max(1).values >= 0) & (tri[..., 0].min(1).values <= W) & \
            (tri[..., 1].max(1).values >= 0) & (tri[..., 1].min(1).values <= H) & (tz.min(1).values > 0)
    span = torch.maximum(x1 - x0, y1 - y0) + 1
    buf = torch.full((H * W,), -1, dtype=torch.int64, device=device)
    fid_all = torch.arange(len(faces), device=device)
    size = 4
    while True:
        sel = valid & (span <= size) & (span > size // 2 if size > 4 else torch.ones_like(valid))
        ids = fid_all[sel]
        for chunk in ids.split(max(1, 2_000_000 // (size * size))):
            if len(chunk) == 0:
                continue
            oy, ox = torch.meshgrid(torch.arange(size, device=device), torch.arange(size, device=device), indexing="ij")
            px = x0[chunk, None] + ox.reshape(1, -1)
            py = y0[chunk, None] + oy.reshape(1, -1)
            m = (px <= x1[chunk, None]) & (py <= y1[chunk, None])
            cx = px.double() + 0.5
            cy = py.double() + 0.5
            t = tri[chunk].double()
            a, b, c = t[:, 0], t[:, 1], t[:, 2]
            area = (b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (c[:, 0] - a[:, 0])
            ok = area.abs() > 1e-12
            w0 = (b[:, None, 0] - cx) * (c[:, None, 1] - cy) - (b[:, None, 1] - cy) * (c[:, None, 0] - cx)
            w1 = (c[:, None, 0] - cx) * (a[:, None, 1] - cy) - (c[:, None, 1] - cy) * (a[:, None, 0] - cx)
            w0 = w0 / area[:, None]
            w1 = w1 / area[:, None]
            w2 = 1 - w0 - w1
            m &= (w0 >= 0) & (w1 >= 0) & (w2 >= 0) & ok[:, None]
            iz = tz[chunk].double().reciprocal()
            invz = w0 * iz[:, None, 0] + w1 * iz[:, None, 1] + w2 * iz[:, None, 2]
            key = (invz * _Z_SCALE).long().clamp(0, _Z_MAX) * (1 << _FID_BITS) + chunk[:, None]
            buf.scatter_reduce_(0, (py * W + px)[m], key[m], reduce="amax")
        if not bool((valid & (span > size)).any()):
            break
        size *= 2
    fid = torch.where(buf >= 0, buf & ((1 << _FID_BITS) - 1), buf)
    return fid.view(H, W)


def _bary(xy, faces, fid, H, W):
    """Barycentric coordinates at pixel centres for the given face map."""
    ys, xs = torch.nonzero(fid >= 0, as_tuple=True)
    f = fid[ys, xs]
    t = xy[faces[f]].double()
    cx, cy = xs.double() + 0.5, ys.double() + 0.5
    a, b, c = t[:, 0], t[:, 1], t[:, 2]
    area = (b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (c[:, 0] - a[:, 0])
    w0 = ((b[:, 0] - cx) * (c[:, 1] - cy) - (b[:, 1] - cy) * (c[:, 0] - cx)) / area
    w1 = ((c[:, 0] - cx) * (a[:, 1] - cy) - (c[:, 1] - cy) * (a[:, 0] - cx)) / area
    return ys, xs, f, torch.stack([w0, w1, 1 - w0 - w1], 1)


# ---------------------------------------------------------------------------
# Shading close to the toyxyz editor (three.js MeshPhysicalMaterial, hemisphere + key light, ACES)

def _srgb_to_linear(c):
    c = np.asarray(c, dtype=np.float64)
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def _linear_to_srgb(c):
    return torch.where(c <= 0.0031308, c * 12.92, 1.055 * c.clamp(min=1e-12) ** (1 / 2.4) - 0.055)


def _aces(c):
    """three.js ACESFilmicToneMapping (exposure 1)."""
    c = c / 0.6
    m1 = torch.tensor([[0.59719, 0.07600, 0.02840], [0.35458, 0.90834, 0.13383], [0.04823, 0.01566, 0.83777]],
                      dtype=c.dtype, device=c.device)
    m2 = torch.tensor([[1.60475, -0.10208, -0.00327], [-0.53108, 1.10813, -0.07276], [-0.07367, -0.00605, 1.07602]],
                      dtype=c.dtype, device=c.device)
    c = c @ m1
    a = c * (c + 0.0245786) - 0.000090537
    b = c * (0.983729 * c + 0.4329510) + 0.238081
    c = (a / b) @ m2
    return c.clamp(0, 1)


def outline_color(rgb):
    """Complement of the body colour, like the toyxyz editor's bodyOutlineColor."""
    h, l, s = colorsys.rgb_to_hls(*rgb)
    if s < 0.08:
        return (1.0, 0.0, 0.8) if l > 0.5 else (0.0, 1.0, 1.0)
    return colorsys.hls_to_rgb((h + 0.5) % 1.0, 0.5, 1.0)


def hex_rgb(s):
    s = s.lstrip("#")
    return tuple(int(s[i:i + 2], 16) / 255 for i in (0, 2, 4))


def render(verts, faces, cam, H, W, body_rgb=(0xd6 / 255, 0xa8 / 255, 0x5f / 255), outline_px=4.0,
           key_dir=(-2.0, 3.05, 3.0), device="cpu", face_body=None, body_rgbs=None):
    """verts in world (Y up). cam: dict(pos, target, fov) -> (HxWx3 float image in [0,1], face id map).

    Several bodies: pass face_body (body index per face) and body_rgbs (one colour per body)."""
    if face_body is None:
        face_body, body_rgbs = np.zeros(len(faces), np.int64), [body_rgb]
    dev = torch.device(device)
    V = torch.as_tensor(verts, dtype=torch.float64, device=dev)
    F = torch.as_tensor(faces, dtype=torch.int64, device=dev)
    pos = torch.as_tensor(cam["pos"], dtype=torch.float64, device=dev)
    tgt = torch.as_tensor(cam["target"], dtype=torch.float64, device=dev)
    fwd = tgt - pos
    fwd = fwd / fwd.norm()
    right = torch.linalg.cross(fwd, torch.tensor([0., 1., 0.], dtype=torch.float64, device=dev))
    right = right / right.norm()
    up = torch.linalg.cross(right, fwd)
    rel = V - pos
    xc, yc, zc = rel @ right, rel @ up, rel @ fwd
    f = (H / 2) / math.tan(math.radians(cam["fov"]) / 2)
    xy = torch.stack([W / 2 + f * xc / zc, H / 2 - f * yc / zc], 1)

    # vertex normals (area weighted), world space
    tv = V[F]
    fn = torch.linalg.cross(tv[:, 1] - tv[:, 0], tv[:, 2] - tv[:, 0])
    vn = torch.zeros_like(V).index_add_(0, F[:, 0], fn).index_add_(0, F[:, 1], fn).index_add_(0, F[:, 2], fn)
    vn = vn / vn.norm(dim=1, keepdim=True).clamp(min=1e-12)

    # inverted hull: back faces pushed outward by outline_px along the projected normal
    nproj = torch.stack([vn @ right, -(vn @ up)], 1)
    nproj = nproj / nproj.norm(dim=1, keepdim=True).clamp(min=1e-9)
    hxy = xy + nproj * outline_px
    ht = hxy[F]
    harea = (ht[:, 1, 0] - ht[:, 0, 0]) * (ht[:, 2, 1] - ht[:, 0, 1]) - (ht[:, 1, 1] - ht[:, 0, 1]) * (ht[:, 2, 0] - ht[:, 0, 0])
    st = xy[F]
    sarea = (st[:, 1, 0] - st[:, 0, 0]) * (st[:, 2, 1] - st[:, 0, 1]) - (st[:, 1, 1] - st[:, 0, 1]) * (st[:, 2, 0] - st[:, 0, 0])
    # front faces have the same screen winding as outward normals facing the camera; find that sign from the data
    facing = (fn @ (-fwd)) > 0
    front_sign = torch.sign((sarea[facing]).sum())
    back = (torch.sign(harea) != front_sign)
    hull_faces = F[back] if outline_px > 0 else F[:0]
    fb = torch.as_tensor(np.asarray(face_body), dtype=torch.int64, device=dev)
    hull_body = fb[back]

    nv = len(V)
    all_xy = torch.cat([xy, hxy]) if outline_px > 0 else xy
    all_z = torch.cat([zc, zc]) if outline_px > 0 else zc
    all_f = torch.cat([F, hull_faces + nv]) if outline_px > 0 else F
    fid = _rasterize(all_xy, all_z, all_f, H, W, dev)

    img = torch.zeros(H, W, 3, dtype=torch.float64, device=dev)
    nbody = len(F)
    ols = torch.tensor([outline_color(c) for c in body_rgbs], dtype=torch.float64, device=dev)
    hull_px = fid >= nbody
    img[hull_px] = ols[hull_body[fid[hull_px] - nbody]]
    body_px = (fid >= 0) & (fid < nbody)
    fid_body = torch.where(body_px, fid, torch.full_like(fid, -1))
    ys, xs, fi, bw = _bary(xy, F, fid_body, H, W)
    # perspective-correct interpolation of normals
    zf = zc[F[fi]]
    pw = bw / zf
    pw = pw / pw.sum(1, keepdim=True)
    n = (vn[F[fi]] * pw[..., None]).sum(1)
    n = n / n.norm(dim=1, keepdim=True)
    p = (V[F[fi]] * pw[..., None]).sum(1)
    view = pos - p
    view = view / view.norm(dim=1, keepdim=True)
    flip = (n * view).sum(1) < 0
    n[flip] = -n[flip]

    albedo = torch.as_tensor(np.stack([_srgb_to_linear(c) for c in body_rgbs]), dtype=torch.float64, device=dev)[fb[fi]]
    L = torch.as_tensor(key_dir, dtype=torch.float64, device=dev)
    L = L / L.norm()
    sky = torch.as_tensor(_srgb_to_linear(hex_rgb("c9dcff")), dtype=torch.float64, device=dev)
    ground = torch.as_tensor(_srgb_to_linear(hex_rgb("253044")), dtype=torch.float64, device=dev)
    hemi = 1.7 * (ground + (sky - ground) * (0.5 * n[:, 1:2] + 0.5))
    ndl = (n @ L).clamp(min=0)[:, None]
    diffuse = albedo / math.pi * (hemi + 3.2 * ndl)
    # GGX specular, roughness .38, F0 .04
    hvec = L[None] + view
    hvec = hvec / hvec.norm(dim=1, keepdim=True)
    ndh = (n * hvec).sum(1).clamp(min=0)[:, None]
    ndv = (n * view).sum(1).clamp(min=1e-4)[:, None]
    a2 = 0.38 ** 4
    D = a2 / (math.pi * (ndh * ndh * (a2 - 1) + 1) ** 2)
    k = 0.38 ** 2 / 2
    G = (ndl / (ndl * (1 - k) + k)) * (ndv / (ndv * (1 - k) + k))
    spec = D * G * 0.04 / (4 * ndl.clamp(min=1e-4) * ndv) * 3.2 * ndl
    col = diffuse + spec
    img[ys, xs] = _linear_to_srgb(_aces(col))
    return img.float().cpu(), fid.cpu()


def default_camera(H, W):
    return dict(pos=(0.0, 1.2, 5.2), target=(0.0, 0.95, 0.0), fov=36.0)


# ---------------------------------------------------------------------------
# Posing the rig to 3D keypoint targets

def _rot_between(a, b):
    """Smallest rotation taking unit vector a to unit vector b."""
    a = a / np.linalg.norm(a)
    b = b / np.linalg.norm(b)
    v = np.cross(a, b)
    c = float(np.clip(a @ b, -1, 1))
    if c < -1 + 1e-9:
        axis = np.cross(a, np.eye(3)[np.argmin(np.abs(a))])
        axis /= np.linalg.norm(axis)
        return 2 * np.outer(axis, axis) - np.eye(3)
    k = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + k + k @ k / (1 + c)


def _axis_angle(axis, ang):
    axis = axis / np.linalg.norm(axis)
    k = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    return np.eye(3) + math.sin(ang) * k + (1 - math.cos(ang)) * k @ k


def _frac_rot(r, t):
    """r^t for a rotation matrix (geodesic fraction)."""
    ang = math.acos(np.clip((np.trace(r) - 1) / 2, -1, 1))
    if ang < 1e-9:
        return np.eye(3)
    axis = np.array([r[2, 1] - r[1, 2], r[0, 2] - r[2, 0], r[1, 0] - r[0, 1]])
    if np.linalg.norm(axis) < 1e-9:  # 180 degrees
        w, v = np.linalg.eigh((r + np.eye(3)) / 2)
        axis = v[:, -1]
    return _axis_angle(axis, ang * t)


def _nearest_rot(m):
    """Closest rotation matrix (polar decomposition)."""
    u, _, vt = np.linalg.svd(m)
    return u @ np.diag([1, 1, np.sign(np.linalg.det(u @ vt))]) @ vt


def quat_pose(q):
    """Quaternion [x, y, z, w] (any length) -> the pose rotation the renderer uses. The 3D Pose Editor reads its
    rotations with this, and OpenPose to 3D Body rounds its fitted pose through it, so both give the same bits."""
    q = np.asarray(q, dtype=np.float64)
    return _quat(q / np.linalg.norm(q))


def _kabsch(p, q):
    """Rotation r minimising |r p - q| (rows are points, both about the same pivot)."""
    u, _, vt = np.linalg.svd(q.T @ p)
    d = np.sign(np.linalg.det(u @ vt))
    return u @ np.diag([1, 1, d]) @ vt


def _basis(x, y):
    """Orthonormal frame with x along x (lateral) and y close to y (up)."""
    x = x / np.linalg.norm(x)
    z = np.cross(x, y)
    z /= np.linalg.norm(z)
    y = np.cross(z, x)
    return np.stack([x, y, z], 1)


class Poser:
    """Turns world-space targets into per-bone rotations (applied after bind-local)."""

    def __init__(self, rig):
        self.rig = rig
        self.n = len(rig.names)
        self.pose = np.tile(np.eye(3), (self.n, 1, 1))
        self.root_t = np.zeros(3)
        rest = rig.bind
        i = rig.idx
        # knee / elbow hinge axes in the upper bone's local frame (flexing moves the lower bone forward for
        # elbows and backward for knees)
        self.hinge = {}
        for up, lo, end, bend in [("l_uparm", "l_lowarm", "l_wrist", (0, 0, 1)), ("r_uparm", "r_lowarm", "r_wrist", (0, 0, 1)),
                                  ("l_upleg", "l_lowleg", "l_foot", (0, 0, -1)), ("r_upleg", "r_lowleg", "r_foot", (0, 0, -1))]:
            u = rest[i[lo], :3, 3] - rest[i[up], :3, 3]
            h = np.cross(u, np.array(bend, float))
            h /= np.linalg.norm(h)
            self.hinge[up] = rest[i[up], :3, :3].T @ h

    def g(self):
        return self.rig.globals_(self.pose, self.root_t)

    def rotate_world(self, bone, w, g=None):
        """Rotate bone (and its subtree) by world rotation w about the bone's head."""
        g = self.g() if g is None else g
        b = self.rig.idx[bone]
        p = self.rig.parents[b]
        pr = g[p, :3, :3] if p >= 0 else np.eye(3)
        m = pr @ self.rig.local_r[b]
        # m is a rotation only to float32 precision (the asset's quaternions); m.T as its inverse let the poses
        # drift away from rotations over the spine iterations (bones up to 1.7 % short). Use the inverse, keep
        # the pose a rotation.
        self.pose[b] = _nearest_rot(np.linalg.inv(m) @ w @ m @ self.pose[b])

    def aim(self, bone, child, target_dir):
        g = self.g()
        i = self.rig.idx
        cur = g[i[child], :3, 3] - g[i[bone], :3, 3]
        self.rotate_world(bone, _rot_between(cur, target_dir), g)

    def fit(self, T):
        """T: dict keypoint name -> 3D target (world, metres). Missing keys keep the rest pose."""
        i = self.rig.idx
        has = lambda *ks: all(k in T for k in ks)
        mid = lambda a, b: (T[a] + T[b]) / 2
        # pelvis
        if has("l_hip", "r_hip", "neck"):
            g = self.g()
            cur = _basis(g[i["l_upleg"], :3, 3] - g[i["r_upleg"], :3, 3],
                         g[i["c_neck"], :3, 3] - (g[i["l_upleg"], :3, 3] + g[i["r_upleg"], :3, 3]) / 2)
            want = _basis(T["l_hip"] - T["r_hip"], T["neck"] - mid("l_hip", "r_hip"))
            hip_r = want @ cur.T
            # the pelvis takes the hip line; spine bending follows below
            self.rotate_world("root", hip_r, g)
        # spine: chest frame from shoulders + neck, spread over 4 spine bones
        if has("l_sho", "r_sho", "neck") and has("l_hip", "r_hip"):
            for k, bone in enumerate(["c_spine0", "c_spine1", "c_spine2", "c_spine3"]):
                g = self.g()
                cur = _basis(g[i["l_uparm"], :3, 3] - g[i["r_uparm"], :3, 3],
                             g[i["c_neck"], :3, 3] - g[i["c_spine1"], :3, 3])
                want = _basis(T["l_sho"] - T["r_sho"], T["neck"] - (mid("l_hip", "r_hip") * 0.75 + T["neck"] * 0.25))
                self.rotate_world(bone, _frac_rot(want @ cur.T, 1 / (4 - k)), g)
        # translate so the hip midpoint matches
        if has("l_hip", "r_hip"):
            g = self.g()
            self.root_t += mid("l_hip", "r_hip") - (g[i["l_upleg"], :3, 3] + g[i["r_upleg"], :3, 3]) / 2
        # refine the spine so neck and shoulders land on their targets (cyclic coordinate descent)
        if has("l_sho", "r_sho", "neck", "l_hip", "r_hip"):
            want = np.stack([T["neck"], T["l_sho"], T["r_sho"]])
            for _ in range(12):
                for bone in ["c_spine0", "c_spine1", "c_spine2", "c_spine3"]:
                    g = self.g()
                    cur = np.stack([g[i[b], :3, 3] for b in ("c_neck", "l_uparm", "r_uparm")])
                    pivot = g[i[bone], :3, 3]
                    self.rotate_world(bone, _frac_rot(_kabsch(cur - pivot, want - pivot), 0.5), g)
        # head: lateral from ears/eyes, forward from the nose
        lat = next(((a, b) for a, b in [("l_ear", "r_ear"), ("l_eye", "r_eye")] if has(a, b)), None)
        if lat and has("nose", "neck"):
            g = self.g()
            verts = None
            kp = self.rig.keypoints3d(g, self.rig.skin(g))
            ka, kb = KP.index(lat[0]), KP.index(lat[1])
            cur_x = kp[ka] - kp[kb]
            cur_c = (kp[ka] + kp[kb]) / 2
            cur_up = cur_c - kp[KP.index("neck")]
            cur_f = kp[KP.index("nose")] - cur_c
            want_x = T[lat[0]] - T[lat[1]]
            want_c = mid(*lat)
            want_up = want_c - T["neck"]
            want_f = T["nose"] - want_c
            # frame: x lateral, z forward (nose), y up
            cur = _basis(cur_x, np.cross(cur_f, cur_x))
            want = _basis(want_x, np.cross(want_f, want_x))
            r = want @ cur.T
            self.rotate_world("c_neck", _frac_rot(r, 0.5))
            g = self.g()
            kp = self.rig.keypoints3d(g, self.rig.skin(g))
            cur_x = kp[ka] - kp[kb]
            cur_c = (kp[ka] + kp[kb]) / 2
            cur_f = kp[KP.index("nose")] - cur_c
            cur = _basis(cur_x, np.cross(cur_f, cur_x))
            self.rotate_world("c_head", want @ cur.T)
        # limbs
        for side in ("l", "r"):
            for up, lo, end, ka, kb, kc in [("uparm", "lowarm", "wrist", "sho", "elb", "wri"),
                                            ("upleg", "lowleg", "foot", "hip", "knee", "ank")]:
                a, b, c = f"{side}_{ka}", f"{side}_{kb}", f"{side}_{kc}"
                U, L, E = f"{side}_{up}", f"{side}_{lo}", f"{side}_{end}"
                if not has(a, b):
                    continue
                self.aim(U, L, T[b] - T[a])
                if has(c):
                    u = T[b] - T[a]
                    f = T[c] - T[b]
                    hw = np.cross(u, f)
                    if np.linalg.norm(hw) > 1e-3 * np.linalg.norm(u) * np.linalg.norm(f) * 50:
                        g = self.g()
                        cur_h = g[i[U], :3, :3] @ self.hinge[U]
                        un = u / np.linalg.norm(u)
                        ch = cur_h - un * (cur_h @ un)
                        wh = hw - un * (hw @ un)
                        if np.linalg.norm(ch) > 1e-6 and np.linalg.norm(wh) > 1e-6:
                            ang = math.atan2(np.cross(ch, wh) @ un, ch @ wh)
                            self.rotate_world(U, _axis_angle(un, ang), g)
                    self.aim(L, E, T[c] - T[b])
        # as a 3D Pose Editor value stores it (a quaternion per bone), so the exported pose renders the same
        for b in range(self.n):
            if not np.array_equal(self.pose[b], np.eye(3)):
                self.pose[b] = quat_pose(_mat_to_quat(self.pose[b]))
        return self.g()


# ---------------------------------------------------------------------------
# OpenPose image -> 2D keypoints

# controlnet_aux / DWPose keypoint colours (COCO-18 order)
PALETTE_STD = [(255, 0, 0), (255, 85, 0), (255, 170, 0), (255, 255, 0), (170, 255, 0), (85, 255, 0), (0, 255, 0),
               (0, 255, 85), (0, 255, 170), (0, 255, 255), (0, 170, 255), (0, 85, 255), (0, 0, 255), (85, 0, 255),
               (170, 0, 255), (255, 0, 255), (255, 0, 170), (255, 0, 85)]
# AlekPet PoseNode draws keypoint i with connect_color[i] (a different order)
PALETTE_ALEKPET = [(0, 0, 255), (255, 0, 0), (255, 170, 0), (255, 255, 0), (255, 85, 0), (170, 255, 0), (85, 255, 0),
                   (0, 255, 0), (0, 255, 85), (0, 255, 170), (0, 255, 255), (0, 170, 255), (0, 85, 255), (85, 0, 255),
                   (170, 0, 255), (255, 0, 255), (255, 0, 170), (255, 0, 85)]


def decode_openpose(img, tol=12, min_px=4):
    """img: HxWx3 uint8. Returns (people: list of (18,2) arrays with NaN for missing, palette name).

    Keypoints are the fully saturated discs; limbs are drawn semi-transparent so they never match exactly.
    """
    from scipy import ndimage
    a = img.astype(np.int16)
    best = None
    for name, pal in (("standard", PALETTE_STD), ("alekpet", PALETTE_ALEKPET)):
        comps = []
        for k, c in enumerate(pal):
            m = (np.abs(a - np.array(c)).max(2) <= tol)
            lab, n = ndimage.label(m)
            found = []
            for j in range(1, n + 1):
                ys, xs = np.nonzero(lab == j)
                if len(xs) >= min_px:
                    found.append((len(xs), xs.mean() + 0.5, ys.mean() + 0.5))
            comps.append(found)
        score = sum(1 for f in comps if f)
        # the two palettes share most colours; the nose/neck/shoulder colours tell them apart via geometry:
        # the neck must sit between the shoulders and above the hips
        people = _group_people(comps)
        if people:
            p = people[0]
            if not np.isnan(p[[1, 2, 5]]).any():
                mid = (p[2] + p[5]) / 2
                score += 2 if np.linalg.norm(p[1] - mid) < 0.5 * np.linalg.norm(p[2] - p[5]) + 1 else -2
        if best is None or score > best[0]:
            best = (score, people, name)
    return best[1], best[2]


# COCO-18 tree from the neck: keypoint -> parent
_PARENT = {2: 1, 5: 1, 8: 1, 11: 1, 0: 1, 3: 2, 6: 5, 9: 8, 12: 11, 14: 0, 15: 0, 4: 3, 7: 6, 10: 9, 13: 12, 16: 14, 17: 15}
_ORDER = [2, 5, 8, 11, 0, 3, 6, 9, 12, 14, 15, 4, 7, 10, 13, 16, 17]


def _group_people(comps):
    """Assign keypoint blobs to people: one person per neck, each joint taken from the nearest parent joint."""
    necks = sorted(comps[1], reverse=True)
    if not necks:
        return []
    people = [np.full((18, 2), np.nan) for _ in necks]
    for p, n in zip(people, necks):
        p[1] = (n[1], n[2])
    for k in _ORDER:
        cands = [np.array([x, y]) for _, x, y in comps[k]]
        pairs = []
        for j, p in enumerate(people):
            par = p[_PARENT[k]]
            if np.isnan(par).any():
                continue
            for ci, c in enumerate(cands):
                pairs.append((float(np.linalg.norm(c - par)), j, ci))
        used_p, used_c = set(), set()
        for d, j, ci in sorted(pairs):
            if j in used_p or ci in used_c:
                continue
            people[j][k] = cands[ci]
            used_p.add(j)
            used_c.add(ci)
    people.sort(key=lambda p: p[1, 0])
    return people


def draw_openpose(kp, H, W, stick=4, radius=4):
    """Standard-colour OpenPose drawing (for previews and tests)."""
    import cv2
    canvas = np.zeros((H, W, 3), np.uint8)
    limb_cols = PALETTE_STD
    for li, (a, b) in enumerate(LIMBS):
        if np.isnan(kp[[a, b]]).any():
            continue
        x, y = kp[[a, b], 0], kp[[a, b], 1]
        mx, my = x.mean(), y.mean()
        length = math.hypot(x[0] - x[1], y[0] - y[1])
        ang = math.degrees(math.atan2(y[0] - y[1], x[0] - x[1]))
        poly = cv2.ellipse2Poly((int(mx), int(my)), (int(length / 2), stick), int(ang), 0, 360, 1)
        layer = canvas.copy()
        cv2.fillConvexPoly(layer, poly, limb_cols[li % 18])
        canvas = (canvas * 0.4 + layer * 0.6).astype(np.uint8)
    for k in range(18):
        if not np.isnan(kp[k]).any():
            cv2.circle(canvas, (int(kp[k, 0]), int(kp[k, 1])), radius, PALETTE_STD[k], -1)
    return canvas


# ---------------------------------------------------------------------------
# 2D keypoints -> 3D targets (camera frame: x right, y up, z toward the camera)

_PAIRS = {  # type: [(parent, child) left, right]
    "sho": [(1, 5), (1, 2)], "uarm": [(5, 6), (2, 3)], "farm": [(6, 7), (3, 4)],
    "torso": [(1, 11), (1, 8)], "thigh": [(11, 12), (8, 9)], "shin": [(12, 13), (9, 10)],
}


def lift(kp, rig, tolerance=0.8, head_follow=0.6):
    """kp: (18,2) pixel coords (NaN = missing). Returns dict name->3D (metres, camera frame), scale px/m, info."""
    kp = np.asarray(kp, dtype=np.float64)
    rest = rig.keypoints3d(rig.bind, rig.verts)
    ok = lambda *ks: all(not np.isnan(kp[k]).any() for k in ks)
    L = lambda a, b: float(np.linalg.norm(rest[a] - rest[b]))
    d2 = lambda a, b: float(np.linalg.norm(kp[a] - kp[b]))
    if not ok(1):
        raise ValueError("OpenPose image has no neck keypoint.")
    # upper-body-only pictures: put hips under the neck at rig torso length (flat)
    kp = kp.copy()
    synth_hips = not ok(8) and not ok(11)
    ratios = {}
    for t, pairs in _PAIRS.items():
        r = [d2(a, b) / L(a, b) for a, b in pairs if ok(a, b)]
        if r:
            ratios[t] = max(r)
    if not ratios:
        raise ValueError("OpenPose image needs at least one limb attached to the neck.")
    # drawings rarely keep the rig's proportions (wide shoulders, short torso): take the median bone type as the
    # scale, so one oddly long bone does not make every other bone look foreshortened
    s_g = float(np.median(list(ratios.values())))
    if synth_hips:
        if ok(2, 5):
            v = kp[5] - kp[2]
            down = np.array([-v[1], v[0]])
            down /= np.linalg.norm(down)
            if down[1] < 0:
                down = -down
        else:
            down = np.array([0.0, 1.0])
        for k, sx in ((11, 1), (8, -1)):
            kp[k] = kp[1] + down * L(1, k) * s_g * 0.98 + (np.array([down[1], -down[0]]) * sx * rest[k][0] * s_g if False else 0)
        lat = (kp[5] - kp[2]) if ok(2, 5) else np.array([1.0, 0])
        lat = lat / np.linalg.norm(lat)
        mid = kp[1] + down * L(1, 11) * s_g * 0.98
        kp[11] = mid + lat * abs(rest[11][0]) * s_g
        kp[8] = mid - lat * abs(rest[8][0]) * s_g
    s_eff = {t: max(r, tolerance * s_g) for t, r in ratios.items()}

    def dz(a, b, t):
        """|depth difference| for bone a->b in metres."""
        Lb = L(a, b)
        s = s_eff.get(t, s_g)
        return math.sqrt(max(0.0, (s * Lb) ** 2 - d2(a, b) ** 2)) / s

    P = np.full((18, 3), np.nan)
    X = lambda k: np.array([kp[k, 0] / s_g, -kp[k, 1] / s_g, 0.0])
    P[1] = X(1)
    info = {"scale": s_g, "synth_hips": synth_hips}

    # facing: subject's left shoulder on the image right means facing the camera
    facing = 1.0
    if ok(2, 5):
        facing = 1.0 if kp[5, 0] > kp[2, 0] else -1.0
    elif ok(8, 11):
        facing = 1.0 if kp[11, 0] > kp[8, 0] else -1.0
    # head yaw sign from the nose against the ear (or eye) midpoint
    yaw_sign = 0.0
    for a, b in ((17, 16), (15, 14)):
        if ok(0, a, b):
            yaw_sign = float(np.sign(kp[0, 0] - (kp[a, 0] + kp[b, 0]) / 2))
            break
    if yaw_sign == 0 and ok(0) and (ok(16) != ok(17)):
        yaw_sign = 1.0 if ok(16) else -1.0   # only the right ear visible: turned to the subject's left
    info["facing"], info["yaw_sign"] = facing, yaw_sign

    # torso: shoulders and hips share the yaw sign; lateral depth so that turning toward yaw_sign
    lat_z_sign = -(yaw_sign if yaw_sign != 0 else 1.0) * facing
    for (a, b, t) in ((1, 5, "sho"), (1, 2, "sho")):
        if ok(a, b):
            side = 1 if b == 5 else -1
            P[b] = X(b)
            P[b, 2] = P[a, 2] + side * lat_z_sign * dz(a, b, t)
    for k, side in ((11, 1), (8, -1)):
        if ok(k):
            P[k] = X(k)
    # hip depth: lean forward (neck ahead of hips along the body's forward axis)
    hip_lat = (P[11] - P[8]) if ok(8, 11) else np.array([1.0, 0, 0]) * facing
    best = None
    for sgn in (1, -1):
        Q = P.copy()
        for k, other, side in ((11, 8, 1), (8, 11, -1)):
            if ok(k):
                base = dz(1, k, "torso")
                Q[k, 2] = P[1, 2] + sgn * base
        if ok(8, 11):
            # keep the hip line's yaw: split the lateral depth around the mean
            mz = (Q[8, 2] + Q[11, 2]) / 2
            hz = 0.5 * math.sqrt(max(0.0, (s_eff.get("torso", s_g) * 2 * abs(rest[11][0])) ** 2 - d2(8, 11) ** 2)) / s_g
            Q[11, 2] = mz + lat_z_sign * hz
            Q[8, 2] = mz - lat_z_sign * hz
        mid_h = (Q[8] + Q[11]) / 2 if ok(8, 11) else Q[11 if ok(11) else 8]
        up = Q[1] - mid_h
        latv = (Q[5] - Q[2]) if ok(2, 5) else (Q[11] - Q[8])
        fwd = np.cross(latv, up)
        fwd /= np.linalg.norm(fwd) + 1e-12
        lean = (Q[1] - mid_h) @ fwd
        if best is None or lean > best[0] + 1e-9:
            best = (lean, Q)
    P = best[1]
    mid_h = (P[8] + P[11]) / 2
    up = P[1] - mid_h
    up /= np.linalg.norm(up)
    latv = (P[5] - P[2]) if ok(2, 5) else (P[11] - P[8])
    latv = latv - up * (latv @ up)
    latv /= np.linalg.norm(latv)
    fwd = np.cross(latv, up)
    info["forward"] = fwd

    # limbs: try the four depth-sign combinations, keep the most plausible
    for (a, b, c, tu, tl, arm) in ((5, 6, 7, "uarm", "farm", True), (2, 3, 4, "uarm", "farm", True),
                                  (11, 12, 13, "thigh", "shin", False), (8, 9, 10, "thigh", "shin", False)):
        if not ok(a, b):
            continue
        best = None
        for s1 in (1, -1):
            for s2 in ((1, -1) if ok(c) else (1,)):
                pb = X(b)
                pb[2] = P[a, 2] + s1 * dz(a, b, tu)
                u = pb - P[a]
                pen = 0.0
                if np.linalg.norm(u) < 1e-9:
                    continue
                un = u / np.linalg.norm(u)
                pc = None
                if ok(c):
                    pc = X(c)
                    pc[2] = pb[2] + s2 * dz(b, c, tl)
                    f = pc - pb
                    fn_ = f / (np.linalg.norm(f) + 1e-12)
                    h = np.cross(un, fn_)
                    nat = np.cross(un, fwd if arm else -fwd)
                    if np.linalg.norm(h) > 0.15 and np.linalg.norm(nat) > 0.15:
                        cosv = (h / np.linalg.norm(h)) @ (nat / np.linalg.norm(nat))
                        pen += max(0.0, -0.2 - cosv) * 2.0
                limit = -0.5 if arm else -0.4
                pen += max(0.0, limit - un @ fwd) * 3.0
                pen -= 0.05 * (un @ fwd)
                if best is None or pen < best[0]:
                    best = (pen, pb, pc)
        P[b] = best[1]
        if best[2] is not None:
            P[c] = best[2]

    # head: yaw from nose vs ear/eye midpoint, pitch from the nose height, roll from the ear line
    rest_c = {"ear": ((rest[16] + rest[17]) / 2, abs(rest[17][0] - rest[16][0]) / 2, (16, 17)),
              "eye": ((rest[14] + rest[15]) / 2, abs(rest[15][0] - rest[14][0]) / 2, (14, 15))}
    head_r = None
    for key in ("ear", "eye"):
        rc, a_half, (ri, li) = rest_c[key]
        if ok(0, ri, li):
            nose_rel = rest[0] - rc
            w = np.linalg.norm(kp[li] - kp[ri]) / 2
            mid2 = (kp[li] + kp[ri]) / 2
            roll = math.atan2(-(kp[li, 1] - kp[ri, 1]), kp[li, 0] - kp[ri, 0]) if facing > 0 else \
                math.atan2(-(kp[ri, 1] - kp[li, 1]), kp[ri, 0] - kp[li, 0])
            # undo roll before reading offsets
            cr, sr = math.cos(-roll), math.sin(-roll)
            off = kp[0] - mid2
            off = np.array([cr * off[0] + sr * off[1], -sr * off[0] + cr * off[1]])
            q = off[0] / max(w, 1e-6)
            yaw = math.atan(q * a_half / nose_rel[2])
            head_scale = w / (a_half * max(math.cos(yaw), 0.2))       # px per metre for the head
            Cv = -off[1] / head_scale                                    # nose height above the pair (m)
            A, B = nose_rel[1], nose_rel[2] * math.cos(yaw)
            # A cos(p) - B sin(p) = Cv  (p > 0 nods down)
            rr = math.hypot(A, B)
            phi = math.atan2(B, A)
            pitch = math.acos(max(-1.0, min(1.0, Cv / rr))) - phi
            alt = -math.acos(max(-1.0, min(1.0, Cv / rr))) - phi
            pitch = pitch if abs(pitch) < abs(alt) else alt
            head_r = (_axis_angle(np.array([0, 0, 1.0]), roll) @ _axis_angle(np.array([0, 1.0, 0]), yaw)
                      @ _axis_angle(np.array([1.0, 0, 0]), pitch))
            info["head"] = dict(yaw=math.degrees(yaw), pitch=math.degrees(pitch), roll=math.degrees(roll), pair=key)
            break
    if head_r is not None:
        # place face points: rest offsets from the neck, rotated, anchored at the nose's image position
        for k in (0, 14, 15, 16, 17):
            v = head_r @ (rest[k] - rest[0])
            P[k] = X(0) + v
            P[k, 2] = P[1, 2] + (head_r @ (rest[0] - rest[1]))[2] + v[2]
    return {KP[k]: P[k] for k in range(18) if not np.isnan(P[k]).any()}, s_g, info


# ---------------------------------------------------------------------------
# Whole pipeline

DEFAULT_COLORS = "#d6a85f,#4fd0e0,#d050d0,#70d060"


def openpose_to_body(img, colors=DEFAULT_COLORS, outline_px=4.0, fov=36.0, tolerance=0.8, device="cpu",
                     body=DEFAULT_BODY, return_state=False):
    """img: HxWx3 uint8 OpenPose picture. body: a BODY_TYPES key. Returns (render HxWx3 float, mask HxW float,
    info list), and with return_state the same scene as a 3D Pose Editor value (dict, see pose3d_editor.py)."""
    H, W = img.shape[:2]
    rig = get_body(body)
    people, palette = decode_openpose(img)
    if not people:
        raise ValueError("No OpenPose keypoints found. Use a coloured OpenPose/DWPose/AlekPet picture on black.")
    cols = [hex_rgb(c.strip()) for c in colors.split(",") if c.strip()] or [hex_rgb("#d6a85f")]
    fpx = (H / 2) / math.tan(math.radians(fov) / 2)
    verts_all, faces_all, infos, people_state, pelvis, feet = [], [], [], [], [], []
    for pi, kp in enumerate(people):
        try:
            T, s, info = lift(kp, rig, tolerance=tolerance)
        except ValueError as e:
            infos.append({"error": str(e)})
            continue
        D = fpx / s
        # lift() gives x = px/s, y = -px/s relative to the image origin; move to a camera at the origin looking -z
        W_T = {}
        for k, p in T.items():
            z = p[2]
            x = (p[0] - W / 2 / s) * (D - z) / D
            y = (p[1] + H / 2 / s) * (D - z) / D
            W_T[k] = np.array([x, y, -D + z])
        poser = Poser(rig)
        g = poser.fit(W_T)
        v = rig.skin(g)
        if return_state:
            # Poser.pose is applied after the bind-local rotation, as the editor's "rotations"; the twist bones are
            # left as they are here (no procedural twist), so the editor must not add it ("procedural": False)
            rots = {rig.names[b]: _mat_to_quat(poser.pose[b]) for b in range(len(rig.names))
                    if not np.array_equal(poser.pose[b], np.eye(3))}
            people_state.append({"body": body, "rotations": rots, "root_t": [float(x) for x in poser.root_t],
                                 "procedural": False})
            pelvis.append(g[rig.idx["root"], :3, 3])
            feet.append(min(g[rig.idx[f], 1, 3] for f in ("l_foot", "r_foot")) - rig.bind[rig.idx["l_foot"], 1, 3])
        faces_all.append(rig.faces + sum(len(x) for x in verts_all))
        verts_all.append(v)
        info.update(palette=palette, color=cols[pi % len(cols)])
        infos.append(info)
    if not verts_all:
        raise ValueError("; ".join(i.get("error", "") for i in infos))
    cam = dict(pos=(0.0, 0.0, 0.0), target=(0.0, 0.0, -1.0), fov=fov)
    ok_infos = [i for i in infos if "error" not in i]
    face_body = np.concatenate([np.full(len(rig.faces), j) for j in range(len(verts_all))])
    img_t, fid = render(np.concatenate(verts_all), np.concatenate(faces_all), cam, H, W, outline_px=outline_px,
                        device=device, face_body=face_body, body_rgbs=[i["color"] for i in ok_infos])
    mask = ((fid >= 0) & (fid < len(face_body))).float()
    if not return_state:
        return img_t, mask, infos
    # The camera of this render. The target is on its view axis at the bodies' depth, so orbiting in the editor
    # turns about the bodies; the view direction is the same (0, 0, -1).
    depth = max(0.5, -float(np.mean([p[2] for p in pelvis])))
    cam_state = {"pos": [0.0, 0.0, 0.0], "target": [0.0, 0.0, -depth], "fov": float(fov)}
    state = {"version": 1, "width": W, "height": H, "camera": cam_state, "home_camera": dict(cam_state),
             "floor_y": float(min(feet)), "people": people_state}
    return img_t, mask, infos, state


# ---------------------------------------------------------------------------
# ComfyUI node

class KludgeOpenPoseTo3DBody:
    """OpenPose picture -> shaded 3D body picture for the Anima 3D pose LLLite (toyxyz anima_3dpose_outline)."""

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "openpose": ("IMAGE", {"tooltip": "Coloured OpenPose / DWPose / AlekPet Pose Node picture on black. "
                                              "Several people are fine (one body per neck)."}),
            "body_colors": ("STRING", {"default": DEFAULT_COLORS,
                                       "tooltip": "Body colours, comma separated, one per person (left to right). "
                                                  "The outline uses the complementary colour."}),
            "outline_px": ("FLOAT", {"default": 4.0, "min": 0.0, "max": 16.0, "step": 0.5,
                                     "tooltip": "Outline width in output pixels. The outline_7000 LLLite was trained with 4."}),
            "fov": ("FLOAT", {"default": 36.0, "min": 10.0, "max": 90.0, "step": 1.0,
                              "tooltip": "Camera field of view in degrees (toyxyz editor default 36)."}),
            "proportion_tolerance": ("FLOAT", {"default": 0.8, "min": 0.5, "max": 1.0, "step": 0.05,
                                               "tooltip": "Bones drawn at least this fraction of their expected length are "
                                                          "treated as flat (no depth). Lower it for hand-drawn poses with "
                                                          "odd proportions, raise it for poses detected from photos."}),
            "body_type": (list(BODY_TYPES), {"default": DEFAULT_BODY,
                                             "tooltip": "female: slim (flat belly, narrow waist and shoulders). "
                                                        "mhr: MHR's neutral body. male: broad shoulders. child: about 5 heads tall. The body's bone lengths "
                                                        "are used to read depth, so pick the one the pose was drawn for "
                                                        "(Pose Editor presets of the same name match)."}),
        }}

    RETURN_TYPES = ("IMAGE", "MASK", "STRING")
    RETURN_NAMES = ("image", "mask", "pose3d")
    OUTPUT_TOOLTIPS = ("The 3D body picture.", "The bodies' mask.",
                       "The fitted pose, body and camera as a 3D Pose Editor value: connect it to the editor's "
                       "pose3d_in to fix limbs in 3D. For a batch, the first picture's.")
    FUNCTION = "run"
    CATEGORY = "kludge"
    DESCRIPTION = ("Reads the joints of an OpenPose picture, guesses their depth from how short each bone is drawn, "
                   "poses the MHR body and renders it like the toyxyz 3D Pose Editor (shaded mesh on black, 4 px "
                   "complementary outline). The pose3d output carries the fitted pose to the 3D Pose Editor. Needs "
                   "ComfyUI_toyxyz_test_nodes or ComfyUI_RS_MultiCharacter_Sampler installed for the MHR mesh file.")

    def run(self, openpose, body_colors, outline_px, fov, proportion_tolerance, body_type=DEFAULT_BODY):
        outs, masks, states = [], [], []
        for img in openpose:
            arr = (img[..., :3].clamp(0, 1) * 255).round().to(torch.uint8).cpu().numpy()
            out, mask, _, state = openpose_to_body(arr, colors=body_colors, outline_px=outline_px, fov=fov,
                                                   tolerance=proportion_tolerance, body=body_type, return_state=True)
            outs.append(out)
            masks.append(mask)
            states.append(state)
        return (torch.stack(outs), torch.stack(masks), json.dumps(states[0]))
