"""Build the body files OpenPose to 3D Body and 3D Pose Editor read, from Meta's MHR release.

This pack's own code (MIT). The output is MHR data (Meta, Apache-2.0); it goes in ComfyUI's models folder, never
into this repository.

Input: the two zips of https://github.com/facebookresearch/MHR/releases/tag/v1.2.2
    mhr-assets-v1-common.zip  (rig.npz)
    mhr-assets-v1-lod1.zip    (lod1.npz)
or a folder with rig.npz and lod1.npz already unpacked.

Usage, from the ComfyUI_windows_portable folder:
    python_embeded\\python.exe ComfyUI\\custom_nodes\\comfyui-kludge\\tools\\make_mhr_assets.py <input folder> [<output folder>]
The output folder defaults to <input folder> itself, so putting the zips in ComfyUI\\models\\mhr and running it on
that folder is enough.

Writes:
    mhr_body.json.gz       skeleton, LOD1 mesh of the neutral body (all identity coefficients 0), skinning,
                           twist-bone rules, five face points
    mhr_identity45.bin.gz  the 45 identity shape components (float32, 45 x 18439 x 3, metres)
    LICENSE.txt            Meta's license, copied from the zip
    NOTICE.txt             where the data came from and what was changed

What changes from Meta's data: LOD1 only, centimetres -> metres, skin influences cut from 8 to 4 per vertex (no
vertex has more than 4 nonzero weights), corrective blendshapes and the 72 expression components left out, twist
bones written as rules, and the face points (nose, eyes, ears) chosen here by the geometric rules below.
"""
import argparse
import datetime
import gzip
import hashlib
import io
import json
import sys
import zipfile
from pathlib import Path

import numpy as np

RELEASE = "https://github.com/facebookresearch/MHR/releases/tag/v1.2.2"
ZIPS = {  # name -> (member, sha256 from the release's mhr-assets-v1.json)
    "mhr-assets-v1-common.zip": ("rig.npz", "e8fa874ccdaa12a87ee830d5aac84581c68bde6dceb919836d75c39671c05724"),
    "mhr-assets-v1-lod1.zip": ("lod1.npz", "2ce8cb91de90873ec80813a0c587344738496819ba3f09fefbc5393c40dc6e2e"),
}
N_IDENTITY = 45
SKIN_K = 4


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def load_inputs(src):
    """-> (rig npz, lod1 npz, license bytes)."""
    src = Path(src)
    out, lic = {}, None
    for zname, (member, digest) in ZIPS.items():
        zp = src / zname
        if (src / member).is_file():
            out[member] = np.load(src / member, allow_pickle=False)
            continue
        if not zp.is_file():
            sys.exit(f"Neither {src / member} nor {zp} found. Download {zname} from {RELEASE}")
        got = sha256(zp)
        if got != digest:
            sys.exit(f"{zp}: sha256 {got} does not match the release ({digest}). Download it again.")
        with zipfile.ZipFile(zp) as z:
            out[member] = np.load(io.BytesIO(z.read(member)), allow_pickle=False)
            if "LICENSE.txt" in z.namelist():
                lic = z.read("LICENSE.txt")
    if lic is None and (src / "LICENSE.txt").is_file():
        lic = (src / "LICENSE.txt").read_bytes()
    if lic is None:
        sys.exit(f"Meta's LICENSE.txt not found next to the npz files (it is in both zips of {RELEASE}).")
    return out["rig.npz"], out["lod1.npz"], lic


def _qrot(q, v):
    a, s = q[:3], q[3]
    c = np.cross(a, v)
    return v + 2 * (s * c + np.cross(a, c))


def joint_world(rig, j):
    """Bind position of joint j in metres, from Meta's inverse bind pose (translation, quaternion xyzw, scale)."""
    ibp = rig["inverse_bind_pose"].astype(np.float64)[j]
    t, q, s = ibp[:3], ibp[3:7] / np.linalg.norm(ibp[3:7]), ibp[7]
    return _qrot(np.array([-q[0], -q[1], -q[2], q[3]]), -t) / s * 0.01


def outermost_hit(V, F, origin, direction):
    """Farthest intersection of a ray with triangles F (Moller-Trumbore). -> (face, barycentric weights) or None."""
    a, b, c = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
    e1, e2 = b - a, c - a
    p = np.cross(direction, e2)
    det = (e1 * p).sum(1)
    ok = np.abs(det) > 1e-12
    det = np.where(ok, det, 1.0)
    tv = origin - a
    u = (tv * p).sum(1) / det
    qv = np.cross(tv, e1)
    v = (qv @ direction) / det
    t = (e2 * qv).sum(1) / det
    hit = ok & (u >= 0) & (v >= 0) & (u + v <= 1) & (t > 0)
    if not hit.any():
        return None
    k = int(np.argmax(np.where(hit, t, -np.inf)))
    return F[k], np.array([1 - u[k] - v[k], u[k], v[k]])


def face_points(rig, V, F, skin_idx, skin_w):
    """OpenPose face points on the neutral mesh as vertex weights, by geometric rules (no landmark data used):
      eyes: the eyeball joint (l_eye / r_eye) cast forward (+z) onto the outermost head surface
      nose: the front-most head vertex within 4 mm of the midline (the nose tip)
      ears: the auricle is the part of the head sticking out sideways past the widest point of the cranium above it
            (higher than 1 cm over the eyes), taken as the mesh-connected piece holding the most lateral vertex;
            the point is the centre of its side-view extent (height and depth), cast sideways onto the outermost
            surface.
    Head = vertices whose largest skin weight is on c_head or c_jaw. Returns {name: [[vertex, weight], ...]}."""
    names = [str(x) for x in rig["joint_names"]]
    dom = skin_idx[np.arange(len(skin_idx)), skin_w.argmax(1)]
    head = np.isin(dom, [names.index("c_head"), names.index("c_jaw")])
    HF = F[head[F].all(1)]
    out = {}

    def as_weights(hit, what):
        if hit is None:
            raise RuntimeError(f"no head surface found for {what}")
        f, w = hit
        return [[int(i), float(x)] for i, x in zip(f, w)]

    for key, joint in (("left_eye", "l_eye"), ("right_eye", "r_eye")):
        out[key] = as_weights(outermost_hit(V, HF, joint_world(rig, names.index(joint)), np.array([0, 0, 1.0])), key)
    mid = head & (np.abs(V[:, 0]) < 0.004)
    out["nose"] = [[int(np.argmax(np.where(mid, V[:, 2], -np.inf))), 1.0]]

    eye_y = (joint_world(rig, names.index("l_eye"))[1] + joint_world(rig, names.index("r_eye"))[1]) / 2
    adj = [[] for _ in range(len(V))]
    for a, b in np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]):
        adj[a].append(b)
        adj[b].append(a)
    for key, sign in (("left_ear", 1.0), ("right_ear", -1.0)):
        xs = sign * V[:, 0]
        cranium = xs[head & (V[:, 1] > eye_y + 0.01)].max()
        cand = head & (xs > cranium)
        seed = int(np.argmax(np.where(head, xs, -np.inf)))
        comp, stack = {seed}, [seed]
        while stack:
            for b in adj[stack.pop()]:
                if cand[b] and b not in comp:
                    comp.add(b)
                    stack.append(b)
        P = V[sorted(comp)]
        yc = (P[:, 1].min() + P[:, 1].max()) / 2
        zc = (P[:, 2].min() + P[:, 2].max()) / 2
        out[key] = as_weights(outermost_hit(V, HF, np.array([0.0, yc, zc]), np.array([sign, 0, 0])), key)
    return out


def procedural_rotations(rig):
    """Twist bones (names ending in _proc) as rules: for each rotation axis, the list of [driver bone, driver axis,
    weight] whose rotations it follows. Read from Meta's parameter transform: each model parameter on a _proc row
    is also used by exactly one non-_proc bone row (the driver); weight = proc row value / driver row value."""
    names = [str(x) for x in rig["joint_names"]]
    PT = rig["parameter_transform"].astype(np.float64)
    use = {}
    for j in range(len(names)):
        for a in range(3):
            row = PT[j * 7 + 3 + a]
            for p in np.nonzero(row)[0]:
                use.setdefault(int(p), []).append((j, a, row[p]))
    proc = []
    for j, nm in enumerate(names):
        if not nm.endswith("_proc"):
            continue
        axes = []
        for a in range(3):
            row = PT[j * 7 + 3 + a]
            ent = []
            for p in np.nonzero(row)[0]:
                drv = [(k, b, w) for k, b, w in use[int(p)] if not names[k].endswith("_proc")]
                if len(drv) != 1:
                    raise RuntimeError(f"{nm} axis {a}: expected one driver, found {len(drv)}")
                k, b, wd = drv[0]
                ent.append([int(k), int(b), float(row[p] / wd)])
            axes.append(ent)
        proc.append({"bone": j, "axes": axes})
    return proc


def build(rig, lod):
    names = [str(x) for x in rig["joint_names"]]
    parents = [int(p) for p in rig["joint_parents"]]
    V = lod["base_shape"].astype(np.float64) * 0.01
    F = lod["faces"].astype(np.int64)
    si, sw = lod["skin_indices"].astype(np.int64), lod["skin_weights"].astype(np.float64)
    order = np.argsort(-sw, axis=1, kind="stable")
    si, sw = np.take_along_axis(si, order, 1), np.take_along_axis(sw, order, 1)
    if np.abs(sw[:, SKIN_K:]).max() > 0:
        raise RuntimeError(f"some vertices have more than {SKIN_K} skin influences")
    si, sw = si[:, :SKIN_K], sw[:, :SKIN_K]
    si = np.where(sw > 0, si, 0)
    sv = lod["shape_vectors"]
    if sv.shape[0] < N_IDENTITY or sv.shape[1:] != V.shape:
        raise RuntimeError(f"unexpected shape_vectors {sv.shape}")
    off = rig["joint_offsets"].astype(np.float64) * 0.01
    pre = rig["joint_prerotations"].astype(np.float64)
    body = {
        "format": "kludge.mhr_body.v1",
        "source": f"MHR (Meta, Apache-2.0) {RELEASE}, LOD1",
        "names": names,
        "parents": parents,
        "localTransforms": [{"position": [float(x) for x in t], "quaternion": [float(x) for x in q], "scale": 1.0}
                            for t, q in zip(off, pre)],
        "vertices": [float(x) for x in V.ravel()],
        "faces": [int(x) for x in F.ravel()],
        "skinInfluences": SKIN_K,
        "indices": [int(x) for x in si.ravel()],
        "weights": [float(x) for x in sw.ravel()],
        "shape": {"schema": "MHR.identity45.v1", "coefficients": [0.0] * N_IDENTITY},
        "proceduralRotations": procedural_rotations(rig),
        "openpose": {"landmarks": {k: {"vertices": v} for k, v in face_points(rig, V, F, si, sw).items()}},
    }
    basis = (sv[:N_IDENTITY].astype(np.float64) * 0.01).astype("<f4")
    return body, basis


NOTICE = """MHR body files for comfyui-kludge (OpenPose to 3D Body, 3D Pose Editor)

Made {date} by comfyui-kludge tools/make_mhr_assets.py from:
  MHR, Momentum Human Rig, Copyright (c) Meta Platforms, Inc. and affiliates.
  {release}
  mhr-assets-v1-common.zip (rig.npz), mhr-assets-v1-lod1.zip (lod1.npz)
  Licensed under the Apache License, Version 2.0 (LICENSE.txt in this folder).

Changes from the original files:
  - LOD1 mesh only; lengths converted from centimetres to metres.
  - The mesh is the neutral body (base_shape, all identity coefficients 0).
  - mhr_identity45.bin.gz holds identity components 0-44 of shape_vectors; the 72 expression components and the
    corrective blendshapes are left out.
  - Skin influences cut from 8 to 4 per vertex (no vertex has more than 4 nonzero weights).
  - Twist bones (*_proc) written as rules derived from parameter_transform.
  - Five face points (nose, eyes, ears) added, chosen by geometric rules on the mesh (see the script).
"""


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("src", help="folder with the two MHR zips (or rig.npz and lod1.npz)")
    ap.add_argument("out", nargs="?", help="output folder (default: src)")
    a = ap.parse_args()
    out = Path(a.out or a.src)
    out.mkdir(parents=True, exist_ok=True)
    rig, lod, lic = load_inputs(a.src)
    body, basis = build(rig, lod)
    with gzip.open(out / "mhr_body.json.gz", "wt", encoding="utf-8", compresslevel=9) as f:
        json.dump(body, f, separators=(",", ":"))
    with gzip.open(out / "mhr_identity45.bin.gz", "wb", compresslevel=9) as f:
        f.write(basis.tobytes())
    (out / "LICENSE.txt").write_bytes(lic)  # as shipped, byte for byte
    (out / "NOTICE.txt").write_text(NOTICE.format(date=datetime.date.today().isoformat(), release=RELEASE),
                                    encoding="utf-8")
    for n in ("mhr_body.json.gz", "mhr_identity45.bin.gz", "LICENSE.txt", "NOTICE.txt"):
        print(f"{out / n}  {(out / n).stat().st_size:,} B")


if __name__ == "__main__":
    main()
