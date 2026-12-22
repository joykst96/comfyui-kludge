"""SnapRef Moss character reference for MOSS-Image, computed inside this pack.

Reads SnapRef Moss adapter files (format snapref-moss/1, wiring TA) and computes what the SnapRef Moss node of
https://github.com/ArcAnima/SnapRef (comfyui_nodes/snapref_moss) computes. That node pack is not needed.

  SnapRef Moss (kludge)          one to four pictures of ONE character, read through one softmax (as trained).
  SnapRef Moss Region (kludge)   one picture per layout box: every picture has its own softmax and is read only by
                                 the image tokens of its box, so different characters do not blend.

The read (TA): the block's own attention is the base model's, for every row. The reading rows' image queries, with the
drawing-side increment on q, run one more softmax over the reference keys alone; the result times lam (per layer and
head) is added before the output projection:

    o = W_o(native + r) + dW_o(r)            one softmax
    o = W_o(native + sum_i m_i r_i) + dW_o(sum_i m_i r_i)      per box: m_i is the token mask of box i times its weight

Encoding: every reference goes alone through MOSSImage.preprocess_refs (t = 0, its own positions) with the reading-side
increments on q, k, v, o, ffn_up_gate, ffn_down and the adapter's role vector added to its time embedding. The keys and
values of every block are kept for the foreground tokens only.

THIS FILE IS A MODIFIED DERIVATIVE, not the original SnapRef Moss node. Modified by joykst96, 2026.
It follows comfyui_nodes/snapref_moss of SnapRef (code as of commit a2980cf, Apache License 2.0, see LICENSE-snapref):
core/adapter.py (the file format, its checks, the FP8 restore, one copy of the matrices on the device: _Adapter,
_load_adapter), core/lora.py (_delta), core/imaging.py (the reference picture's size, mask and token mask: _fit_ref,
_fit_mask, _token_keep, _image_to_pil, _alpha_from_mask, _whiten_transparent), core/attn.py (the read and the rotation
of the cached keys: _read, _RefKV), core/runtime.py (the block patch, the encoding and read forwards, the batch rows,
the wrapper, the memory release: _install, _encode_forward, _read_forward, _Rows, _split_rows, _Reader), core/compat.py
(_check_model) and nodes.py (_prepare, the adapter list, the node inputs, the meaning of strength / fidelity / weight /
background).
Changed here:
  1. Per-box reading (not in SnapRef Moss): a loop over the boxes' references with one masked read each.
  2. The references' keys and values are kept per picture and found again by content, so a change of a box, a weight,
     strength or one of several pictures does not encode the other pictures again.
  3. A box's picture is read by the queries of its box only (the same numbers as a masked read of every query).
  4. The read can go through the attention function of the model's own blocks (input attention = model, the
     default): with an int8 model file that is Comfy Kitchen's int8 attention. attention = pytorch is SnapRef Moss's
     read (PyTorch scaled_dot_product_attention) and gives its numbers.
  5. The rotated keys of the last two text lengths are kept, so alternating positive and negative prompts (fidelity
     below 1) copy them back instead of rotating every block's keys at every step.
  6. Not ported: background removal with isnetis (onnxruntime). A picture is read where its mask (or transparency)
     says so, otherwise whole. Also not ported: the picture picker node, the CPU test backend, the status route.
The SnapRef parts stay under the Apache License 2.0; the changes are by joykst96. The SnapRef repository has no NOTICE
file and no copyright line in these sources, so there is none to repeat. The adapter weights are not part of this
repository and are licensed separately by their authors.
"""

import hashlib
import json
import logging
import math
import os
import struct
import threading
import time
import types
import uuid
import weakref
from collections import OrderedDict

import numpy as np
import torch
import torch.nn.functional as F

import folder_paths

logger = logging.getLogger(__name__)

FOLDER = "snapref_moss"
FORMATS = ("snapref-moss-train/1", "snapref-moss/1")
READ_TARGETS = ("q", "k", "v", "o", "ffn_up_gate", "ffn_down")   # reading side: on while a reference is encoded
DRAW_TARGETS = ("q", "o")                                       # drawing side: the reading rows' image tokens
MAX_REFERENCES = 4
NO_ADAPTER = "put an adapter in models/snapref_moss"
BACKGROUNDS = ("auto", "remove", "keep")
ATTENTIONS = ("model", "pytorch")
ENC_KEY = "kludge_snapref_moss_encode"
RUN_KEY = "kludge_snapref_moss_run"
WRAPPER_TYPE = "diffusion_model"            # comfy.patcher_extension.WrappersMP.DIFFUSION_MODEL
WRAPPER_KEY = "kludge_snapref_moss"
OTHER_WRAPPER_KEYS = ("snapref_moss",)      # the SnapRef Moss node's own wrapper: two readers would both read
# not passed on to the reference stream: this node's keys, the batch layout of the sampled image, and block
# replacements (skip-layer guidance must not skip blocks while a reference is encoded)
_DROP_FOR_ENCODE = (RUN_KEY, ENC_KEY, "cond_or_uncond", "uuids", "optimized_attention_override", "patches_replace")

_ADAPTER_DIR = os.path.join(folder_paths.models_dir, FOLDER)
if FOLDER not in folder_paths.folder_names_and_paths:
    folder_paths.folder_names_and_paths[FOLDER] = ([_ADAPTER_DIR], {".safetensors"})


# ---------------------------------------------------------------------------------------------------------------------
# Adapter file

TOKEN = 16
REF_MAX_PIXELS = 524_288          # 0.5 MP = 2,048 tokens, as in training
MASK_THRESHOLD = 0.5
OPAQUE_FROM = 250                 # an alpha channel whose minimum is at least this counts as "no transparency"
SCALE_SUFFIX = "_scale"
KEEP_ON_CPU = 2                   # adapter files kept in RAM (the most recently used)
_lock = threading.Lock()
_adapters = OrderedDict()         # (real path, mtime, size) -> _Adapter


def adapter_files():
    """Adapters in models/snapref_moss, then SnapRef Moss files someone put into models/loras ("loras/<name>")."""
    names = sorted(folder_paths.get_filename_list(FOLDER), reverse=True)
    try:
        loras = folder_paths.get_filename_list("loras")
    except Exception:  # noqa: BLE001
        loras = []
    names += ["loras/" + n for n in sorted(loras, reverse=True)
              if "snapref" in os.path.basename(n).lower() and "moss" in os.path.basename(n).lower()]
    return names or [NO_ADAPTER]


def adapter_path(name):
    if not name or name == NO_ADAPTER:
        raise RuntimeError(f"SnapRef Moss: no adapter file. Put the SnapRef Moss .safetensors into {_ADAPTER_DIR} "
                           "and refresh the node (R) or restart ComfyUI.")
    path = folder_paths.get_full_path("loras", name[len("loras/"):]) if name.startswith("loras/") \
        else folder_paths.get_full_path(FOLDER, name)
    if not path or not os.path.isfile(path):
        raise RuntimeError(f"SnapRef Moss: adapter '{name}' was not found (looked in {_ADAPTER_DIR} and models/loras).")
    return path


def _read_meta(path):
    """The adapter's description from the safetensors header alone (8-byte length + JSON)."""
    with open(path, "rb") as handle:
        head = handle.read(8)
        if len(head) != 8:
            raise RuntimeError("not a safetensors file (no header)")
        (size,) = struct.unpack("<Q", head)
        if size > 100 * 1024 * 1024:
            raise RuntimeError(f"header too large ({size} bytes)")
        raw = handle.read(size)
    if len(raw) != size:
        raise RuntimeError("header cut short (the file is incomplete, perhaps still downloading)")
    header = json.loads(raw)
    text = ((header.get("__metadata__") or {}) if isinstance(header, dict) else {}).get("snapref")
    if not text:
        raise RuntimeError("no SnapRef description in the file: this is not a SnapRef Moss adapter")
    meta = json.loads(text)
    if not isinstance(meta, dict):
        raise RuntimeError("the adapter description is not an object")
    return meta


class _Adapter:
    """One adapter file: read.layers.<i>.<target>.A / .B, draw.layers.<i>.<target>.A / .B, lam (layers, heads),
    role (dim,). Matrices are float32, bfloat16 or FP8 (float8_e4m3fn with a float32 scale per row in <key>_scale,
    turned back into bf16 here). ONE copy of the matrices is kept on the compute device."""

    def __init__(self, path):
        from safetensors import safe_open
        self.path, self.name = path, os.path.basename(path)
        m = self.meta = _read_meta(path)
        fmt = m.get("format")
        if fmt == "anima_ref_kv/1":
            raise RuntimeError(f"{self.name} is a SnapRef adapter for Anima; use it with Anima SnapRef (kludge).")
        if fmt not in FORMATS:
            raise RuntimeError(f"{self.name} is not a SnapRef Moss adapter this node reads (format {fmt!r}; it reads "
                               f"{', '.join(FORMATS)}). A newer adapter needs a newer version of this node pack: "
                               "https://github.com/joykst96/comfyui-kludge/blob/main/MAINTENANCE.md")
        if m.get("wiring") != "TA":
            raise RuntimeError(f"{self.name} uses the wiring {m.get('wiring')!r}; this node reads TA adapters only.")
        # v4 keeps the format string, but its top-level tensors are the style branch: read the old way it would
        # give a style reference without a word.
        if any(key in m for key in ("modes", "multi", "character_rank")):
            raise RuntimeError(f"{self.name} has separate character and style branches (SnapRef Moss v4 or later), which "
                               "this deprecated node does not read. Use the SnapRef Moss node of "
                               "https://github.com/ArcAnima/SnapRef, or pick snapref_moss_v1_pre1 here.")
        for key in ("layers", "rank", "alpha", "dim", "heads"):
            if key not in m:
                raise RuntimeError(f"{self.name}: the description has no '{key}'")
        if tuple(m.get("read_targets", READ_TARGETS)) != READ_TARGETS or tuple(m.get("draw_targets", DRAW_TARGETS)) != DRAW_TARGETS:
            raise RuntimeError(f"{self.name}: increments on {m.get('read_targets')} / {m.get('draw_targets')}; this node "
                               f"computes {list(READ_TARGETS)} / {list(DRAW_TARGETS)}. A newer adapter needs a newer "
                               "version of this node pack.")
        self.read, self.draw, self.lam, self.role = {}, {}, None, None
        self.stored = set()                # dtypes the matrices were stored in (for the log)
        with safe_open(path, framework="pt") as f:
            keys = set(f.keys())
            for k in sorted(keys):
                if k.endswith(SCALE_SUFFIX) and k[:-len(SCALE_SUFFIX)] in keys:
                    continue               # the per-row scale of an FP8 matrix: read together with its matrix
                t = f.get_tensor(k)
                if k.startswith(("read.", "draw.")):
                    self.stored.add(str(t.dtype).replace("torch.", ""))
                    if k + SCALE_SUFFIX in keys:
                        t = (t.float() * f.get_tensor(k + SCALE_SUFFIX).float()).to(torch.bfloat16)
                if k.startswith("read."):
                    self.read[k[5:]] = t
                elif k.startswith("draw."):
                    self.draw[k[5:]] = t
                elif k == "lam":
                    self.lam = t.float()
                elif k == "role":
                    self.role = t.float()
        self.layers, self.heads, self.dim = int(m["layers"]), int(m["heads"]), int(m["dim"])
        self.scale = float(m["alpha"]) / float(m["rank"])
        if self.lam is None or tuple(self.lam.shape) != (self.layers, self.heads):
            raise RuntimeError(f"{self.name}: lam is {None if self.lam is None else tuple(self.lam.shape)}, "
                               f"expected ({self.layers}, {self.heads})")
        for side, state, targets in (("read", self.read, READ_TARGETS), ("draw", self.draw, DRAW_TARGETS)):
            missing = [f"{side}.layers.{i}.{t}.{ab}" for i in range(self.layers) for t in targets for ab in "AB"
                       if f"layers.{i}.{t}.{ab}" not in state]
            if missing:
                raise RuntimeError(f"{self.name}: {len(missing)} tensors missing (first: {missing[0]}); "
                                   "the file is damaged or incomplete")
        if self.read["layers.0.q.A"].shape[1] != self.dim:
            raise RuntimeError(f"{self.name}: matrices are {tuple(self.read['layers.0.q.A'].shape)}, the description "
                               f"says dim {self.dim}")
        if self.role is not None and self.role.numel() != self.dim:
            raise RuntimeError(f"{self.name}: role has {self.role.numel()} entries, expected {self.dim}")
        # identity of this file content in cache keys: the same after the file is dropped from RAM and read again
        stat = os.stat(path)
        self.token = hashlib.sha1(f"{os.path.realpath(path)}|{stat.st_mtime_ns}|{stat.st_size}".encode()).hexdigest()
        self._device = None

    def _bank(self, state, targets, device, dtype):
        return [{t: (state[f"layers.{i}.{t}.A"].to(device=device, dtype=dtype),
                     state[f"layers.{i}.{t}.B"].to(device=device, dtype=dtype)) for t in targets}
                for i in range(self.layers)]

    def on(self, device, dtype):
        """(reading-side increments, drawing-side increments, role or None) on the device, in the dtype the model
        computes in: per layer {target: (A, B)}."""
        key = (str(device), dtype)
        d = self._device
        if d is None or d[0] != key:
            self._device = None        # drop the old copy before the new one is allocated
            d = (key, self._bank(self.read, READ_TARGETS, device, dtype), self._bank(self.draw, DRAW_TARGETS, device, dtype),
                 None if self.role is None else self.role.to(device))
            self._device = d
        return d[1], d[2], d[3]

    def release(self):
        self._device = None


def _load_adapter(path):
    """The shared _Adapter of a file; read again when the file changed (size or modification time)."""
    stat = os.stat(path)
    key = (os.path.realpath(path), stat.st_mtime_ns, stat.st_size)
    with _lock:
        ad = _adapters.get(key)
        if ad is not None:
            _adapters.move_to_end(key)
            return ad
        for old in [k for k in _adapters if k[0] == key[0]]:      # the same file, rewritten
            _adapters.pop(old).release()
        ad = _Adapter(path)
        _adapters[key] = ad
        while len(_adapters) > KEEP_ON_CPU:
            _adapters.popitem(last=False)[1].release()
        return ad


def _delta(x, ab, scale):
    """Low-rank increment s * B(A(x)), computed next to the base layer and never merged into its weights."""
    h = F.linear(F.linear(x, ab[0].to(x.dtype)), ab[1].to(x.dtype))
    return h if scale == 1.0 else h * scale


# ---------------------------------------------------------------------------------------------------------------------
# Reference pictures (PIL + numpy, exactly as the adapter's training prepared them)

def _resample():
    from PIL import Image
    return getattr(Image, "Resampling", Image).LANCZOS


def _fit_ref(img):
    """(PIL picture of at most 0.5 MP with sides multiples of 16, (scaled w, scaled h, x0, y0, x1, y1) of the crop).
    The aspect ratio is kept, a centre crop removes at most 15 pixels, a smaller picture is not enlarged."""
    w, h = img.size
    s0 = min(1.0, math.sqrt(REF_MAX_PIXELS / (w * h)))
    rw, rh = max(TOKEN, int(w * s0) // TOKEN * TOKEN), max(TOKEN, int(h * s0) // TOKEN * TOKEN)
    s = max(rw / w, rh / h)
    nw, nh = max(rw, int(math.ceil(w * s))), max(rh, int(math.ceil(h * s)))
    im = img.resize((nw, nh), _resample())
    x0, y0 = (nw - rw) // 2, (nh - rh) // 2
    box = (x0, y0, x0 + rw, y0 + rh)
    return im.crop(box), (nw, nh) + box


def _fit_mask(alpha, size, box):
    """an alpha array of the source picture through the same resize + crop as the picture -> [0, 1] float32"""
    from PIL import Image
    im = Image.fromarray(np.asarray(alpha, dtype=np.uint8))
    return np.asarray(im.resize(size, _resample()).crop(box), dtype=np.float32) / 255.0


def _token_keep(mask):
    """[H, W] in [0, 1] -> indices of the foreground tokens (mean of the 16 x 16 block at least the threshold),
    row-major (the latent's flatten order)"""
    H, W = mask.shape
    th, tw = H // TOKEN, W // TOKEN
    m = np.asarray(mask, dtype=np.float64)[:th * TOKEN, :tw * TOKEN].reshape(th, TOKEN, tw, TOKEN).mean((1, 3))
    return np.flatnonzero((m >= MASK_THRESHOLD).reshape(-1))


def _image_to_pil(image):
    """IMAGE [H, W, C] in [0, 1] -> PIL RGB (8-bit values are recovered exactly from x / 255)"""
    from PIL import Image
    return Image.fromarray(np.clip(np.round(np.asarray(image, dtype=np.float32)[:, :, :3] * 255.0), 0, 255).astype(np.uint8), "RGB")


def _alpha_from_mask(mask, size):
    """ComfyUI MASK [H, W] (1 = transparent / painted out, Load Image's convention) -> (alpha uint8 or None, note).
    None: no mask, a mask of another size (Load Image gives 64 x 64 zeros for an opaque picture) or nothing masked."""
    if mask is None:
        return None, ""
    m = np.asarray(mask, dtype=np.float32)
    if m.ndim == 3:
        m = m[0]
    if tuple(m.shape) != (size[1], size[0]):
        blank = m.size <= 64 * 64 and float(np.abs(m).max()) == 0.0
        return None, "" if blank else f"mask {m.shape[1]}x{m.shape[0]} does not match the picture {size[0]}x{size[1]}: ignored"
    alpha = np.clip(np.round((1.0 - m) * 255.0), 0, 255).astype(np.uint8)
    return (alpha, "") if alpha.min() < OPAQUE_FROM else (None, "")


def _whiten_transparent(rgb, alpha):
    """Paint the fully transparent pixels white: Load Image keeps whatever colour a PNG stores under its transparent
    area (often black), while training put transparency on white. Only alpha 0 is touched."""
    from PIL import Image
    a = np.asarray(rgb, dtype=np.uint8)
    hole = np.asarray(alpha) == 0
    if not hole.any():
        return rgb
    a = a.copy()
    a[hole] = 255
    return Image.fromarray(a, "RGB")


class _Reference:
    """One prepared reference: its latent in model space (1, C, h, w) on the CPU, the indices of the tokens whose
    keys are read (None = all) and its weight against the other references of its softmax."""

    __slots__ = ("latent", "keep", "weight", "note", "digest")

    def __init__(self, latent, keep, weight, note):
        self.latent = latent.detach().to("cpu")
        self.keep = None if keep is None else torch.as_tensor(keep, dtype=torch.long).reshape(-1).cpu()
        self.weight, self.note = float(weight), note
        h = hashlib.sha1()
        t = self.latent.float().contiguous()
        h.update(str(tuple(t.shape)).encode())
        h.update(t.numpy().tobytes())
        h.update(b"all" if self.keep is None else self.keep.numpy().tobytes())
        self.digest = h.hexdigest()


def _prepare(model, vae, dm, image, mask, weight, background, label):
    """IMAGE (+ MASK) -> _Reference. background: auto = the mask or transparency where there is one, else the whole
    picture; remove = the same, but an error without a mask; keep = the whole picture."""
    rgb = _image_to_pil(image[0].detach().float().cpu().numpy())
    alpha, note = _alpha_from_mask(None if mask is None else mask.detach().float().cpu().numpy(), rgb.size)
    if note:
        logger.warning("[SnapRef Moss] %s: %s", label, note)
    if alpha is not None:
        rgb = _whiten_transparent(rgb, alpha)
    ref, geom = _fit_ref(rgb)
    grid = (ref.size[1] // TOKEN, ref.size[0] // TOKEN)
    keep, src = None, "every key"
    if background != "keep":
        if alpha is not None:
            keep, src = _token_keep(_fit_mask(alpha, (geom[0], geom[1]), tuple(geom[2:]))), "mask"
            if not len(keep):                                    # training: no foreground token -> every key
                keep, src = None, "mask found nothing, every key"
        elif background == "remove":
            raise RuntimeError(f"SnapRef Moss: background 'remove' needs a mask for {label} (connect Load Image's MASK "
                               "of a transparent picture, or a background-removal node).")
    img = torch.from_numpy(np.asarray(ref.convert("RGB"), dtype=np.float32) / 255.0)[None]
    raw = vae.encode(img[:, :, :, :3])
    latent = model.get_model_object("process_latent_in")(raw)
    channels = getattr(dm, "latent_channels", None)
    if latent.ndim != 4 or tuple(latent.shape[-2:]) != grid or (channels is not None and latent.shape[1] != channels):
        raise RuntimeError(f"SnapRef Moss: the VAE gave a latent of shape {tuple(latent.shape)} for a {ref.size[0]}x{ref.size[1]} "
                           f"picture; MOSS-Image needs {channels or '?'} channels on a {grid[1]}x{grid[0]} grid. "
                           "Connect the VAE that belongs to MOSS-Image.")
    total = grid[0] * grid[1]
    note = f"{label} {ref.size[0]}x{ref.size[1]}, keys {total if keep is None else len(keep)}/{total} ({src})"
    return _Reference(latent, None if keep is None else torch.from_numpy(keep), weight, note)


# ---------------------------------------------------------------------------------------------------------------------
# The references' keys and values

def _pair_frequencies(axes_dim, theta=10000.0):
    """omega per rotation pair of a head, float64 on the CPU. MOSS-Image RoPE is split-half: pair j of a head is its
    elements j and j + D/2; the pairs run axis by axis over (r, f, h, w)."""
    return torch.cat([float(theta) ** (-2.0 * torch.arange(d // 2, dtype=torch.float64) / d) for d in axes_dim])


class _RefKV:
    """K/V of every block for the kept tokens of the references of ONE softmax, concatenated: kv (1, layers, 2, R, D).

    The keys were computed at f = 0 and are used at f = the call's text length (the geometry they were trained in), so
    they are rotated along the f axis. Only the f pairs of a head change. Their values at f = 0 are kept aside (an
    eighth of the K/V) and every rotation starts from them, so the keys are exactly what one rotation gives however
    often the text length changes."""

    def __init__(self, kv, sizes, heads, axes_dim):
        self.kv, self.sizes, self.heads = kv, [int(n) for n in sizes], int(heads)
        self.total = int(kv.shape[3])
        self.f_shift = 0.0
        self.P = kv.shape[-1] // self.heads // 2
        omega = _pair_frequencies(axes_dim)
        if omega.numel() != self.P:
            raise RuntimeError(f"SnapRef Moss: RoPE axes {tuple(axes_dim)} give {omega.numel()} pairs, the model's heads have {self.P}")
        start = sum(d // 2 for d in axes_dim[:1])
        self.f_pairs = slice(start, start + axes_dim[1] // 2)
        self.omega_f = omega[self.f_pairs]
        self._f0 = None          # (a, b): the f pairs' halves at f = 0, each (1, layers, R, heads, n_f)
        self._left = OrderedDict()   # f -> (a, b) as they were when the keys last left f (at most KEEP_ROTATIONS)

    KEEP_ROTATIONS = 2

    def rotate_to(self, f_shift):
        """With fidelity below 1 the positive and the negative prompt, of different lengths, alternate at every step.
        The halves of a length the keys leave are kept (an eighth of the K/V each), so coming back to it is a copy of
        the same numbers instead of 42 layers of rotation (about 14 ms per switch, 1.5 s per image with two boxes)."""
        f_shift = float(f_shift)
        if f_shift == self.f_shift or self.total == 0:
            return
        k = self.kv[:, :, 0].unflatten(-1, (self.heads, 2 * self.P))            # a view: (1, layers, R, heads, head dim)
        fp = self.f_pairs
        a, b = k[..., fp], k[..., self.P + fp.start:self.P + fp.stop]
        if self._f0 is None:
            if self.f_shift != 0.0:
                raise RuntimeError("SnapRef Moss: the reference keys lost their f = 0 values")
            self._f0 = (a.clone(), b.clone())
        elif self.f_shift not in self._left:
            self._left[self.f_shift] = (a.clone(), b.clone())
            while len(self._left) > self.KEEP_ROTATIONS:
                self._left.popitem(last=False)
        kept = self._left.get(f_shift)
        if kept is not None:
            self._left.move_to_end(f_shift)
            a.copy_(kept[0])
            b.copy_(kept[1])
        else:
            a0, b0 = self._f0
            ang = f_shift * self.omega_f                 # the angle in float64 on the CPU, the rotation in float32
            c = torch.cos(ang).to(device=a.device, dtype=torch.float32)
            s = torch.sin(ang).to(device=a.device, dtype=torch.float32)
            for i in range(self.kv.shape[1]):            # layer by layer: the float32 temporaries stay small
                x, y = a0[:, i].to(torch.float32), b0[:, i].to(torch.float32)
                a[:, i] = (x * c - y * s).to(a.dtype)
                b[:, i] = (x * s + y * c).to(b.dtype)
        self.f_shift = f_shift

    @property
    def nbytes(self):
        n = self.kv.numel() * self.kv.element_size()
        for pair in ([self._f0] if self._f0 is not None else []) + list(self._left.values()):
            n += sum(t.numel() * t.element_size() for t in pair)
        return n


_STORE = OrderedDict()      # cache key -> _RefKV: the K/V of the latest run's softmaxes, found again by content


def _release_all():
    _STORE.clear()
    with _lock:
        for ad in _adapters.values():
            ad.release()


def _hook_memory_release():
    """Drop the K/V and the adapters' device copies with ComfyUI's unload_all_models (Free model, /free) and a forced
    soft_empty_cache. They live outside ComfyUI's accounting, so nothing else would ever free them."""
    try:
        import comfy.model_management as mm
    except ImportError:
        return
    for name in ("unload_all_models", "soft_empty_cache"):
        orig = getattr(mm, name, None)
        if orig is None or getattr(orig, "_kludge_snapref_moss_hooked", False):
            continue

        def wrapped(*a, _orig=orig, _name=name, **k):
            if _name == "unload_all_models" or k.get("force") or (a and a[0]):
                _release_all()
            return _orig(*a, **k)
        wrapped._kludge_snapref_moss_hooked = True
        setattr(mm, name, wrapped)


_hook_memory_release()


def _model_token(dm):
    """Identity of a diffusion model object in cache keys (id() is reused after a model is unloaded)."""
    token = dm.__dict__.get("_kludge_snapref_moss_token")
    if token is None:
        token = uuid.uuid4().hex
        dm._kludge_snapref_moss_token = token
    return token


# ---------------------------------------------------------------------------------------------------------------------
# Batch rows

class _Rows:
    """A set of batch rows with view access when they are contiguous."""

    def __init__(self, idx, B):
        self.idx = [int(i) for i in idx]
        self.n = len(self.idx)
        self.all = self.idx == list(range(B))
        contiguous = self.n > 0 and self.idx == list(range(self.idx[0], self.idx[0] + self.n))
        self.slice = slice(self.idx[0], self.idx[0] + self.n) if contiguous else None

    def take(self, t):
        if self.all:
            return t
        if self.slice is not None:
            return t[self.slice]
        return t.index_select(0, torch.tensor(self.idx, dtype=torch.long, device=t.device))


def _split_rows(cond_or_uncond, B):
    """Batch rows of the positive (0) and the other entries; ComfyUI stacks equal chunks in cond_or_uncond order."""
    cu = list(cond_or_uncond)
    if not cu or B % len(cu):
        raise RuntimeError(f"SnapRef Moss: a batch of {B} does not split into the {len(cu)} cond/uncond parts ComfyUI "
                           "reports. Another custom node changed the batch on the way to the model.")
    per = B // len(cu)
    cond = [j * per + r for j, c in enumerate(cu) if c == 0 for r in range(per)]
    other = [j * per + r for j, c in enumerate(cu) if c != 0 for r in range(per)]
    return cond, other


class _Run:
    """What the blocks need in one model call. The reading rows are worked out from the batch a block actually
    receives and the cond_or_uncond it carries, not from what the wrapper saw: a wrapper further in may split or
    reorder the batch, and each part must still read (or not read) correctly.

    reads: [(K/V of one softmax, region or None, log bias per key or None)]; a region is (token indices or None for
    every token, the mask's values at those tokens (1, tokens, 1)). exact: the read runs in PyTorch's attention
    whatever the model's attention backend is."""

    __slots__ = ("reads", "draw", "scale", "lam", "hw", "uncond_scale", "exact", "_rows")

    def __init__(self, reads, draw, scale, lam, hw, uncond_scale, exact):
        self.reads, self.draw, self.scale, self.lam, self.hw, self.uncond_scale = reads, draw, scale, lam, hw, uncond_scale
        self.exact = exact
        self._rows = {}

    def rows(self, B, to):
        cu = tuple(to.get("cond_or_uncond") or (0,))
        key = (B, cu)
        if key not in self._rows:
            cond, other = _split_rows(cu, B)
            scale = None
            if self.uncond_scale > 0.0 and other:        # every row reads, the others times uncond_scale
                scale = torch.ones(B, dtype=torch.float32)
                scale[other] = self.uncond_scale
                cond = list(range(B))
            self._rows[key] = (_Rows(cond, B), scale) if cond else None
        return self._rows[key]


# ---------------------------------------------------------------------------------------------------------------------
# Block forward

_MM = None
_q_rope_kernel = None       # None = not tried yet


def _mm():
    global _MM
    if _MM is None:
        import comfy.ldm.moss_image.model as MM
        _MM = MM
    return _MM


def _install(dm):
    """Replace forward on every block of dm.layers (idempotent). The replacement looks at transformer_options: without
    this file's keys it calls the forward that was there, so it can stay on the model while it runs without a
    reference. Skip-layer guidance and other "dit" block replacements keep working: their original_block calls
    block(...), which lands here."""
    for i, block in enumerate(dm.layers):
        block._kmoss_index = i
        if block.__dict__.get("_kmoss_installed"):
            continue
        block._kmoss_prev = block.__dict__.get("forward")     # an earlier instance-level forward is chained, not lost
        block.forward = types.MethodType(_patched_forward, block)
        block._kmoss_installed = True


def _stock(block, x, mod, pe, to, ref, ref_kv, kv_out, mask):
    prev = block._kmoss_prev
    if prev is not None:
        return prev(x, mod, pe, to, ref, ref_kv, kv_out, mask)
    return type(block).forward(block, x, mod, pe, to, ref, ref_kv, kv_out, mask)


def _patched_forward(self, x, mod, pe, transformer_options={}, ref=None, ref_kv=None, kv_out=None, mask=None):
    to = transformer_options
    enc = to.get(ENC_KEY) if to else None
    if enc is not None:
        return _encode_forward(self, enc, x, mod, pe, to, ref, ref_kv, kv_out, mask)
    run = to.get(RUN_KEY) if to else None
    if run is None:
        return _stock(self, x, mod, pe, to, ref, ref_kv, kv_out, mask)
    rows = run.rows(x.shape[0], to)
    if rows is None:                       # this call carries no reading row (an uncond part split off on the way here)
        return _stock(self, x, mod, pe, to, ref, ref_kv, kv_out, mask)
    if ref is not None or ref_kv is not None or kv_out is not None:
        raise RuntimeError("SnapRef Moss cannot read in a call that also carries ComfyUI's own reference latents "
                           "(an edit / reference conditioning). Use one or the other.")
    return _read_forward(self, run, rows, x, mod, pe, to, mask)


def _project_qkv(block, y):
    if block.fused_qkv:
        return block.proj["qkv"](y).chunk(3, dim=-1)
    return block.proj["q"](y), block.proj["k"](y), block.proj["v"](y)


def _situ(y):
    import comfy.ops
    f = getattr(comfy.ops, "INPUT_ACT_EAGER", {}).get("situ")
    if f is not None:
        return f(y)
    hidden, gate = y.chunk(2, dim=-1)
    return _mm().situ(hidden, gate)


def _encode_forward(block, enc, x, mod, pe, to, ref, ref_kv, kv_out, mask):
    """A block while a reference is encoded: the reading-side increments on q, k, v, o, ffn_up_gate, ffn_down."""
    import comfy.ops
    MM = _mm()
    lo, s = enc[0][block._kmoss_index], enc[1]
    if ref is not None:
        raise RuntimeError("SnapRef Moss: unexpected in-sequence references while encoding a reference")
    y = MM.modulate(x, block.norm1, mod, 0, None)
    if block.fused_qkv:
        qkv = block.proj["qkv"](y)
        D = qkv.shape[-1] // 3
        for n, t in enumerate(("q", "k", "v")):
            qkv[:, :, n * D:(n + 1) * D] += _delta(y, lo[t], s).to(qkv.dtype)
        q, k, v = qkv.chunk(3, dim=-1)
    else:
        q, k, v = (block.proj[t](y) for t in ("q", "k", "v"))
        q += _delta(y, lo["q"], s).to(q.dtype)
        k += _delta(y, lo["k"], s).to(k.dtype)
        v += _delta(y, lo["v"], s).to(v.dtype)
    del y
    out = MM.attention(q, k, v, block.q_norm, block.k_norm, pe, block.num_heads, block.comfy_attention, to, ref_kv, kv_out, mask)
    del q, k, v
    o = block.proj["o"](out)
    o += _delta(out, lo["o"], s).to(o.dtype)
    x = MM.residual(x, o, mod, 2, None)
    del out, o
    y = MM.modulate(x, block.norm2, mod, 3, None)
    u = block.proj["ffn_up_gate"](y)
    u += _delta(y, lo["ffn_up_gate"], s).to(u.dtype)
    del y
    act = _situ(u)                                   # the activated input the down projection sees
    f = comfy.ops.linear_input_act(block.proj["ffn_down"], u, "situ")
    f += _delta(act, lo["ffn_down"], s).to(f.dtype)
    return MM.residual(x, f, mod, 5, None)


def _norm_rope_q(block, q, pe):
    """RMSNorm + RoPE of a query alone -> (B, N, H, D): comfy_kitchen's fused kernel, or (a ComfyUI without it, a
    device it does not serve) the model's own differentiable path, which computes the same thing."""
    global _q_rope_kernel
    import comfy.model_management
    import comfy.ops
    import comfy.quant_ops
    B, N, _ = q.shape
    q = q.view(B, N, block.num_heads, -1)
    ck = getattr(comfy.quant_ops, "ck", None)
    if _q_rope_kernel is None:
        _q_rope_kernel = hasattr(ck, "rms_rope_split_half1")
    if _q_rope_kernel and not comfy.model_management.in_training:
        scale, _, stream = comfy.ops.cast_bias_weight(block.q_norm, q, offloadable=True)
        try:
            return ck.rms_rope_split_half1(q, pe, scale, block.q_norm.eps)
        except (RuntimeError, AttributeError, TypeError, ValueError, AssertionError, NotImplementedError) as e:
            _q_rope_kernel = False          # remembered: the fallback serves every later call
            logger.info("[SnapRef Moss] fused query kernel unavailable (%s: %s); using the plain path",
                        type(e).__name__, str(e)[:200])
        finally:
            comfy.ops.uncast_bias_weight(block.q_norm, scale, None, stream)
    return _mm().rope_split_half(block.q_norm(q), pe)


def _ref_heads(t, heads, B):
    """(1, R, H*D) -> (B, H, R, D)"""
    h = t.reshape(t.shape[0], t.shape[1], heads, -1).transpose(1, 2)
    return h if B == h.shape[0] else h.expand(B, -1, -1, -1).contiguous()


def _read(block, q_th, kv, i, lam, bias, to, exact):
    """One softmax over the reference keys alone (they never compete with the image's own keys), scaled per head by
    lam. bias: None (the trained read) or a finite log bias per key, which moves the softmax's mass between the
    references and leaves the total read at lam.
    The softmax runs in the attention function the model's own attention uses (Comfy Kitchen's int8 kernel under
    --use-ck-attention, about 4x faster here than PyTorch's on bf16), or with exact in PyTorch's, which is what
    SnapRef Moss computes."""
    heads, n = block.num_heads, q_th.shape[0]
    k_r, v_r = _ref_heads(kv.kv[:, i, 0], heads, n), _ref_heads(kv.kv[:, i, 1], heads, n)
    if bias is not None:
        bias = bias.to(device=q_th.device, dtype=q_th.dtype).reshape(1, 1, 1, -1)
    if exact:
        r = F.scaled_dot_product_attention(q_th, k_r, v_r) if bias is None else F.scaled_dot_product_attention(q_th, k_r, v_r, attn_mask=bias)
    else:
        import comfy.ldm.modules.attention as CA
        r = CA.optimized_attention(q_th, k_r, v_r, heads, mask=bias, skip_reshape=True, skip_output_reshape=True,
                                   transformer_options=to, preferred_attention=block.comfy_attention)
    return r * lam.reshape(1, -1, 1, 1).to(r.dtype)


def _merge(t):
    """(B, H, N, D) -> (B, N, H*D)"""
    B, H, N, D = t.shape
    return t.transpose(1, 2).reshape(B, N, H * D)


def _read_forward(block, run, rows, x, mod, pe, to, mask):
    """A block in a read call: the base operations on the full batch, the read on the reading rows' image queries.
    mask (an additive bias on the text keys, e.g. a conditioning weight node) belongs to the block's own attention
    and is passed through; the read is a softmax over reference keys only and has no text key to bias."""
    import comfy.ops
    MM = _mm()
    C, row_scale = rows
    i = block._kmoss_index
    H = block.num_heads
    HW = run.hw
    draw, s = run.draw[i], run.scale

    y = MM.modulate(x, block.norm1, mod, 0, None)
    q, k, v = _project_qkv(block, y)
    # q~ = W_q h + dW_q h on the reading rows' image tokens, taken before anything normalizes q
    q_t = C.take(q)[:, :HW].clone()
    q_t += _delta(C.take(y)[:, :HW], draw["q"], s).to(q_t.dtype)
    del y
    out = MM.attention(q, k, v, block.q_norm, block.k_norm, pe, H, block.comfy_attention, to, None, None, mask)
    del q, k, v
    q_th = _norm_rope_q(block, q_t, pe[:, :HW]).transpose(1, 2)
    del q_t
    r = None
    for kv, region, bias in run.reads:
        idx = None if region is None else region[0]
        # a box's picture is read by the queries of its box only (a softmax row depends on its own query alone)
        ri = _read(block, q_th if idx is None else q_th.index_select(2, idx), kv, i, run.lam[i], bias, to, run.exact)
        if row_scale is not None:                                         # the negative rows read a smaller share
            ri = ri * row_scale.to(device=ri.device, dtype=ri.dtype).reshape(-1, 1, 1, 1)
        ri = _merge(ri)
        if region is not None:
            ri = ri * region[1].to(ri.dtype)
        if idx is not None:
            if r is None:
                r = ri.new_zeros((ri.shape[0], HW, ri.shape[2]))
            r.index_add_(1, idx, ri)
        else:
            r = ri if r is None else r + ri
        del ri
    del q_th
    # o = W_o(native + r) + dW_o(r) on the reading rows' image tokens, W_o(native) everywhere else
    d = _delta(r, draw["o"], s)
    r = r.to(out.dtype)
    if C.all:
        out[:, :HW] += r
        o = block.proj["o"](out)
        o[:, :HW] += d.to(o.dtype)
    elif C.slice is not None:
        out[C.slice, :HW] += r
        o = block.proj["o"](out)
        o[C.slice, :HW] += d.to(o.dtype)
    else:
        idx = torch.tensor(C.idx, dtype=torch.long, device=out.device)
        sub = out.index_select(0, idx)
        sub[:, :HW] += r
        out.index_copy_(0, idx, sub)
        o = block.proj["o"](out)
        sub = o.index_select(0, idx)
        sub[:, :HW] += d.to(o.dtype)
        o.index_copy_(0, idx, sub)
    del out, r, d
    x = MM.residual(x, o, mod, 2, None)
    del o
    y = MM.modulate(x, block.norm2, mod, 3, None)
    y = block.proj["ffn_up_gate"](y)
    return MM.residual(x, comfy.ops.linear_input_act(block.proj["ffn_down"], y, "situ"), mod, 5, None)


# ---------------------------------------------------------------------------------------------------------------------
# Boxes

def box_list(bboxes):
    """Create Bounding Boxes' bboxes output ([[{x, y, width, height}, ...]] in canvas pixels) -> list of boxes."""
    if isinstance(bboxes, dict):
        return [bboxes]
    if isinstance(bboxes, list) and bboxes and isinstance(bboxes[0], list):
        return bboxes[0]
    return list(bboxes or [])


def token_mask(box, canvas_w, canvas_h, H, W, grow, feather):
    """(H*W,) float32 in the latent's row-major token order (MOSS flattens the latent, patch size 1).
    A token is inside when its centre is in the box widened by grow tokens; feather fades the next tokens linearly."""
    x0 = box["x"] / canvas_w * W
    x1 = (box["x"] + box["width"]) / canvas_w * W
    y0 = box["y"] / canvas_h * H
    y1 = (box["y"] + box["height"]) / canvas_h * H
    cy = torch.arange(H, dtype=torch.float32) + 0.5
    cx = torch.arange(W, dtype=torch.float32) + 0.5
    dy = torch.clamp(torch.maximum(y0 - cy, cy - y1) - grow, min=0.0)[:, None]
    dx = torch.clamp(torch.maximum(x0 - cx, cx - x1) - grow, min=0.0)[None, :]
    d = torch.sqrt(dx * dx + dy * dy)
    m = torch.clamp(1.0 - d / feather, min=0.0) if feather > 0 else (d <= 0).float()
    return m.reshape(-1)


# ---------------------------------------------------------------------------------------------------------------------
# One node run

class _Reader:
    """The pictures of one node, read through one adapter.

    groups: one list of _Reference per softmax (SnapRef Moss: one group with every picture; Region: one group per
    picture). regions: None, or per group (box, weight) with canvas / grow / feather.
    strength scales lam (0 = the base model, 1 = as trained). uncond_scale: the rows that are not positive read too,
    their read times this factor (0 = as trained: only the positive rows read; the node's fidelity is 1 - it)."""

    def __init__(self, adapter_path_, groups, strength, uncond_scale, base_model, exact=False, regions=None, canvas=None,
                 grow=0.0, feather=0.0):
        self.adapter_path = adapter_path_
        self.exact = bool(exact)
        self.groups = groups
        self.strength, self.uncond_scale = float(strength), min(1.0, max(0.0, float(uncond_scale)))
        self._base = weakref.ref(base_model)
        self.regions, self.canvas, self.grow, self.feather = regions, canvas, float(grow), float(feather)
        self._lam, self._masks = None, {}

    @property
    def adapter(self):
        """Looked up by path at every use, not held: ComfyUI keeps a node's output (and so this reader) for as long
        as its inputs stay the same, and a reader holding its adapter would pin every adapter file tried in RAM."""
        return _load_adapter(self.adapter_path)

    def _encode(self, dm, group, device, dtype, to):
        read, _draw, role = self.adapter.on(device, dtype)
        to = {k: v for k, v in (to or {}).items() if k not in _DROP_FOR_ENCODE}
        to[ENC_KEY] = (read, self.adapter.scale)
        hook = None
        if role is not None:      # time_embedding(t = 0) + role, rounded as the training stream: out + role.to(out dtype)

            def add_role(module, args, out):
                return out + role.to(device=out.device, dtype=out.dtype)
            hook = dm.time_embedding.register_forward_hook(add_role)
        parts = []
        try:
            for r in group:
                part = dm.preprocess_refs([r.latent.to(device=device, dtype=dtype)], to)     # (1, layers, 2, tokens, D)
                if r.keep is not None:       # post-RoPE keys: dropping tokens after the encoding is exact
                    part = part.index_select(3, r.keep.to(part.device))
                parts.append(part)
        finally:
            if hook is not None:
                hook.remove()
        kv = parts[0] if len(parts) == 1 else torch.cat(parts, dim=3)
        heads = dm.layers[0].num_heads
        axes = tuple(getattr(dm, "rope_axes_dim", None) or [kv.shape[-1] // heads // 4] * 4)
        return _RefKV(kv, [p.shape[3] for p in parts], heads, axes)

    def _kvs(self, dm, x, to):
        """The K/V of every group, from the store where the same pictures were encoded for the same model before."""
        base = self._base()
        token = self.adapter.token
        common = (token, _model_token(dm), getattr(base, "current_weight_patches_uuid", None), str(x.device), x.dtype)
        keys = [common + (tuple(r.digest for r in g),) for g in self.groups]
        for old in [k for k in _STORE if k not in keys]:        # the old K/V go before the new ones are allocated
            del _STORE[old]
        new = [g for k, g in zip(keys, self.groups) if k not in _STORE]
        if new:
            with _lock:                        # _lock is not reentrant: self.adapter takes it, so no lookup in here
                for ad in _adapters.values():
                    if ad.token != token:
                        ad.release()
            t0 = time.perf_counter()
            for k, g in zip(keys, self.groups):
                if k not in _STORE:
                    _STORE[k] = self._encode(dm, g, x.device, x.dtype, to)
            logger.info("[SnapRef Moss] %d of %d picture(s) encoded in %.2f s; keys %s, K/V %.0f MB", sum(len(g) for g in new),
                        sum(len(g) for g in self.groups), time.perf_counter() - t0,
                        ", ".join("+".join(str(n) for n in _STORE[k].sizes) for k in keys),
                        sum(_STORE[k].nbytes for k in set(keys)) / 2 ** 20)
        return [_STORE[k] for k in keys]

    @staticmethod
    def _bias(group, kv):
        ws = [r.weight for r, n in zip(group, kv.sizes) if n > 0]
        if not ws or all(w == ws[0] for w in ws):
            return None
        return torch.cat([torch.full((n,), math.log(r.weight), dtype=torch.float32) for r, n in zip(group, kv.sizes) if n > 0])

    def _region_masks(self, H, W, device):
        key = (H, W, str(device))
        if key not in self._masks:
            cw, ch = self.canvas
            if abs(cw / ch - W / H) > 0.02:
                logger.warning("[SnapRef Moss Region] the boxes are for a %dx%d canvas but the latent is %dx%d tokens; "
                               "set width / height to the size of the image", cw, ch, W, H)
            raw = torch.stack([token_mask(b, cw, ch, H, W, self.grow, self.feather) for b, _w in self.regions])
            raw = raw / torch.clamp(raw.sum(0, keepdim=True), min=1.0)           # overlaps share
            out = []
            for m, (_b, w) in zip(raw, self.regions):
                idx = torch.nonzero(m > 0).reshape(-1)
                if idx.numel() == m.numel():
                    out.append((None, (m * w).to(device).reshape(1, H * W, 1)))
                else:
                    out.append((idx.to(device), (m[idx] * w).to(device).reshape(1, -1, 1)))
            self._masks[key] = out
            logger.info("[SnapRef Moss Region] %dx%d tokens, box cover %s (grow %g, feather %g)", H, W,
                        ", ".join(f"{(m > 0).float().mean().item():.3f}" for m in raw), self.grow, self.feather)
        return self._masks[key]

    def wrapper(self, executor, x, timestep, context, transformer_options={}, **kwargs):
        cu = list(transformer_options.get("cond_or_uncond") or [0])
        if 0 not in cu and self.uncond_scale <= 0.0:
            return executor(x, timestep, context, transformer_options, **kwargs)
        if kwargs.get("ref_kv") is not None or len(kwargs.get("ref_latents") or ()) > 0:
            raise RuntimeError("SnapRef Moss cannot read in a call that also carries ComfyUI's own reference latents "
                               "(an edit / reference conditioning). Use one or the other.")
        dm = executor.class_obj
        _install(dm)
        kvs = self._kvs(dm, x, transformer_options)
        H, W = x.shape[-2], x.shape[-1]
        masks = self._region_masks(H, W, x.device) if self.regions is not None else [None] * len(kvs)
        reads = []
        for g, kv, m in zip(self.groups, kvs, masks):
            if kv.total == 0 or (m is not None and m[1].shape[1] == 0):      # no key kept, or a box without a token
                continue
            kv.rotate_to(float(context.shape[1]))
            reads.append((kv, m, self._bias(g, kv)))
        if not reads:
            return executor(x, timestep, context, transformer_options, **kwargs)
        ad = self.adapter
        _read_side, draw, _role = ad.on(x.device, x.dtype)
        if self._lam is None or self._lam.device != x.device:
            lam = ad.lam.to(x.device)
            self._lam = lam if self.strength == 1.0 else lam * self.strength
        to = dict(transformer_options)
        to[RUN_KEY] = _Run(reads, draw, ad.scale, self._lam, H * W, self.uncond_scale, self.exact)
        return executor(x, timestep, context, to, **kwargs)

    def patch(self, model_patcher, name):
        """A clone of the ModelPatcher that reads this reader's pictures. A SnapRef Moss reader already on the model
        (this pack's or the SnapRef Moss node's) is replaced: two of them would each read into the same blocks."""
        m = model_patcher.clone()
        _install(m.model.diffusion_model)
        for key in (WRAPPER_KEY,) + OTHER_WRAPPER_KEYS:
            if m.wrappers.get(WRAPPER_TYPE, {}).get(key):
                m.remove_wrappers_with_key(WRAPPER_TYPE, key)
                logger.warning("[%s] the model already carried a SnapRef Moss node; this node replaces it. "
                               "Put every picture into ONE node.", name)
        m.add_wrapper_with_key(WRAPPER_TYPE, WRAPPER_KEY, self.wrapper)
        # outermost: a wrapper that calls the blocks itself without the executor would otherwise skip the read
        w = m.wrappers[WRAPPER_TYPE]
        m.wrappers[WRAPPER_TYPE] = {WRAPPER_KEY: w.pop(WRAPPER_KEY), **w}
        return m


def _check_model(dm, adapter):
    """Raises unless dm is a MOSS-Image model of the shape this file patches and the adapter was made for its size."""
    if getattr(dm, "layers", None) is None or not hasattr(dm, "preprocess_refs") or not hasattr(dm, "time_embedding"):
        raise RuntimeError(f"SnapRef Moss works with MOSS-Image models only; the connected model is {type(dm).__name__}. "
                           "(For Anima use Anima SnapRef.)")
    block = dm.layers[0]
    proj = getattr(block, "proj", {})
    names = (("qkv",) if getattr(block, "fused_qkv", False) else ("q", "k", "v")) + ("o", "ffn_up_gate", "ffn_down")
    missing = [f"Block.{n}" for n in ("norm1", "norm2", "q_norm", "k_norm", "proj", "num_heads", "fused_qkv", "comfy_attention")
               if not hasattr(block, n)] + [f"Block.proj[{n!r}]" for n in names if n not in proj]
    MM = _mm()
    import comfy.ops
    missing += [f"moss_image.model.{n}" for n in ("modulate", "residual", "attention", "rope_split_half", "situ") if not hasattr(MM, n)]
    missing += [f"comfy.ops.{n}" for n in ("cast_bias_weight", "uncast_bias_weight", "linear_input_act") if not hasattr(comfy.ops, n)]
    if missing:
        raise RuntimeError("SnapRef Moss does not fit this ComfyUI's MOSS-Image code (missing: " + ", ".join(missing) +
                           "). See https://github.com/joykst96/comfyui-kludge/blob/main/MAINTENANCE.md")
    width = getattr(getattr(dm, "video_embedder", None), "out_features", None)
    problems = []
    if len(dm.layers) != adapter.layers:
        problems.append(f"{adapter.layers} layers (the model has {len(dm.layers)})")
    if block.num_heads != adapter.heads:
        problems.append(f"{adapter.heads} heads (the model has {block.num_heads})")
    if width is not None and width != adapter.dim:
        problems.append(f"width {adapter.dim} (the model has {width})")
    if problems:
        raise RuntimeError(f"SnapRef Moss: {adapter.name} was trained for a model with {', '.join(problems)}. "
                           "Use it with the MOSS-Image model it was made for.")


def _pictures(image_1, kw):
    """[(n, IMAGE, MASK or None, weight)] of the connected pictures with a weight above 0"""
    out = []
    for n in range(1, MAX_REFERENCES + 1):
        image = image_1 if n == 1 else kw.get(f"image_{n}")
        weight = float(kw.get(f"weight_{n}", 1.0))
        if image is not None and weight > 0.0:
            out.append((n, image, kw.get(f"mask_{n}"), weight))
    return out


# ---------------------------------------------------------------------------------------------------------------------
# Nodes

_STRENGTH_TIP = "How strongly the picture(s) are read: 1 = as trained, 0 = off (the model alone), up to 2"
_FIDELITY_TIP = ("1 = as trained: keep every detail of the picture. Lower gives the prompt more room (the negative pass "
                 "reads the picture too, so CFG pushes less toward it): 0.5 to 0.75 frees the outfit while the "
                 "character holds")
_BACKGROUND_TIP = ("Which part of a picture is read. auto: where the mask (or transparency) says so, the whole picture "
                   "without a mask. remove: the same, but an error without a mask. keep: the whole picture")
_MASK_TIP = "mask of image_{n} as Load Image gives it (transparent or painted out = not read)"
_ATTENTION_TIP = ("Which attention function reads the pictures. model: the one the model's own blocks use (an int8 model "
                  "file asks for Comfy Kitchen's int8 attention, which reads about 4x faster; the picture differs about as "
                  "much as from a 1% change of strength). pytorch: PyTorch's, the same numbers as the SnapRef Moss node")


class KludgeSnapRefMoss:
    @classmethod
    def INPUT_TYPES(cls):
        opt = {}
        for n in range(2, MAX_REFERENCES + 1):
            opt[f"image_{n}"] = ("IMAGE", {"tooltip": "another picture of the SAME character (e.g. the full body when the first is a face)"})
        for n in range(1, MAX_REFERENCES + 1):
            opt[f"mask_{n}"] = ("MASK", {"tooltip": _MASK_TIP.format(n=n)})
        for n in range(1, MAX_REFERENCES + 1):
            opt[f"weight_{n}"] = ("FLOAT", {"default": 1.0, "min": 0.0, "max": 2.0, "step": 0.05,
                                            "tooltip": f"how much image_{n} counts against the other pictures (0 = ignored); "
                                                       "the total stays what strength says"})
        opt["attention"] = (list(ATTENTIONS), {"default": "model", "tooltip": _ATTENTION_TIP})
        return {
            "required": {
                "model": ("MODEL",),
                "vae": ("VAE",),
                "adapter": (adapter_files(), {"tooltip": "SnapRef Moss adapter (models/snapref_moss)"}),
                "image_1": ("IMAGE", {"tooltip": "a picture of the character; write the scene in the prompt. Shrunk to at "
                                                 "most 0.5 megapixels as in training, never enlarged"}),
                "strength": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 2.0, "step": 0.05, "tooltip": _STRENGTH_TIP}),
                "fidelity": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 1.0, "step": 0.05, "tooltip": _FIDELITY_TIP}),
                "background": (list(BACKGROUNDS), {"default": "auto", "tooltip": _BACKGROUND_TIP}),
            },
            "optional": opt,
        }

    RETURN_TYPES = ("MODEL",)
    FUNCTION = "apply"
    CATEGORY = "kludge"
    DEPRECATED = True
    DESCRIPTION = ("Deprecated: use the SnapRef Moss node of github.com/ArcAnima/SnapRef (v4). Reads PRE1 adapters only. "
                   "Character reference for MOSS-Image with a SnapRef Moss adapter: one to four pictures of one "
                   "character, the scene in the prompt. For several characters use SnapRef Moss Region.")

    def apply(self, model, vae, adapter, image_1, strength, fidelity, background, **kw):
        pics = _pictures(image_1, kw)
        if not pics or float(strength) == 0.0:
            return (model,)
        path = adapter_path(adapter)
        ad = _load_adapter(path)
        dm = model.model.diffusion_model
        _check_model(dm, ad)
        refs = [_prepare(model, vae, dm, image, mask, weight, background, f"image_{n}") for n, image, mask, weight in pics]
        logger.info("[SnapRef Moss] %s (%s): %s; strength %g, fidelity %g", ad.name, "/".join(sorted(ad.stored)),
                    "; ".join(f"{r.note}, weight {r.weight:g}" for r in refs), float(strength), float(fidelity))
        reader = _Reader(path, [refs], strength, 1.0 - min(1.0, max(0.0, float(fidelity))), model.model,
                         exact=kw.get("attention", "model") == "pytorch")
        return (reader.patch(model, "SnapRef Moss"),)


class KludgeSnapRefMossRegion:
    @classmethod
    def INPUT_TYPES(cls):
        opt = {}
        for n in range(1, MAX_REFERENCES + 1):
            if n > 1:
                opt[f"image_{n}"] = ("IMAGE", {"tooltip": f"a picture of the character for box_{n}"})
            opt[f"mask_{n}"] = ("MASK", {"tooltip": _MASK_TIP.format(n=n)})
            if n > 1:
                opt[f"box_{n}"] = ("INT", {"default": n, "min": 1, "max": 64,
                                           "tooltip": f"number of the box for image_{n}, as in the Create Bounding Boxes preview"})
            opt[f"weight_{n}"] = ("FLOAT", {"default": 1.0, "min": 0.0, "max": 2.0, "step": 0.05,
                                            "tooltip": f"strength of image_{n} inside its box (1 = as trained, 0 = off)"})
        # last: workflows saved before this input existed keep their widget values in place
        opt["attention"] = (list(ATTENTIONS), {"default": "model", "tooltip": _ATTENTION_TIP})
        return {
            "required": {
                "model": ("MODEL",),
                "vae": ("VAE",),
                "adapter": (adapter_files(), {"tooltip": "SnapRef Moss adapter (models/snapref_moss)"}),
                # forceInput: the frontend draws BOUNDING_BOX as a one-box x/y/width/height editor otherwise
                # (Nodes 2.0 then loses the link); core nodes taking bboxes use force_input=True too.
                "bboxes": ("BOUNDING_BOX", {"forceInput": True, "tooltip": "bboxes output of Create Bounding Boxes"}),
                "width": ("INT", {"default": 1024, "min": 16, "max": 16384, "step": 16,
                                  "tooltip": "the width set on Create Bounding Boxes (the image width)"}),
                "height": ("INT", {"default": 1024, "min": 16, "max": 16384, "step": 16,
                                   "tooltip": "the height set on Create Bounding Boxes (the image height)"}),
                "image_1": ("IMAGE", {"tooltip": "a picture of the character for box_1"}),
                "box_1": ("INT", {"default": 1, "min": 1, "max": 64,
                                  "tooltip": "number of the box for image_1, as in the Create Bounding Boxes preview"}),
                "strength": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 2.0, "step": 0.05, "tooltip": _STRENGTH_TIP}),
                "fidelity": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 1.0, "step": 0.05, "tooltip": _FIDELITY_TIP}),
                "grow": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 64.0, "step": 0.5,
                                   "tooltip": "widen every box by this many tokens (16 px each). Keep 0 when boxes "
                                              "touch: a wider box lets the neighbour's accessories leak in"}),
                "feather": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 64.0, "step": 0.5,
                                      "tooltip": "fade the read out over this many tokens outside the box. Keep 0 "
                                                 "when boxes touch"}),
                "background": (list(BACKGROUNDS), {"tooltip": _BACKGROUND_TIP}),
            },
            "optional": opt,
        }

    RETURN_TYPES = ("MODEL",)
    FUNCTION = "apply"
    CATEGORY = "kludge"
    DEPRECATED = True
    DESCRIPTION = ("Deprecated: use the SnapRef Moss node of github.com/ArcAnima/SnapRef (v4) with Separate characters. "
                   "Reads PRE1 adapters only. SnapRef Moss with one character per layout box (Create Bounding Boxes -> MOSS-Image Layout Prompt): "
                   "each picture is read only inside its box, so different characters do not blend.")

    def apply(self, model, vae, adapter, bboxes, width, height, image_1, box_1, strength, fidelity, grow, feather,
              background, **kw):
        boxes = box_list(bboxes)
        if not boxes:
            raise RuntimeError("SnapRef Moss Region: no boxes in bboxes")
        pics = _pictures(image_1, kw)
        if not pics or float(strength) == 0.0:
            return (model,)
        path = adapter_path(adapter)
        ad = _load_adapter(path)
        dm = model.model.diffusion_model
        _check_model(dm, ad)
        groups, regions = [], []
        for n, image, mask, weight in pics:
            bi = int(box_1) if n == 1 else int(kw.get(f"box_{n}", n))
            if not 1 <= bi <= len(boxes):
                raise RuntimeError(f"SnapRef Moss Region: box_{n} is {bi}, but there are {len(boxes)} boxes")
            b = boxes[bi - 1]
            if b.get("width", 0) <= 0 or b.get("height", 0) <= 0:
                raise RuntimeError(f"SnapRef Moss Region: box {bi} is empty")
            ref = _prepare(model, vae, dm, image, mask, 1.0, background, f"image_{n}")
            groups.append([ref])
            regions.append((b, weight))
            logger.info("[SnapRef Moss Region] image_%d -> box %d (x %s, y %s, %sx%s), weight %g; %s", n, bi, b["x"],
                        b["y"], b["width"], b["height"], weight, ref.note)
        reader = _Reader(path, groups, strength, 1.0 - min(1.0, max(0.0, float(fidelity))), model.model,
                         exact=kw.get("attention", "model") == "pytorch", regions=regions, canvas=(width, height),
                         grow=grow, feather=feather)
        return (reader.patch(model, "SnapRef Moss Region"),)
