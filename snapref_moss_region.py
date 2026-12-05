"""SnapRef Moss per bounding box: one character reference per layout box on MOSS-Image.

Needs the SnapRef Moss node pack (https://github.com/ArcAnima/SnapRef, comfyui_nodes/snapref_moss) installed next to
this pack: its code loads the adapter, prepares and encodes the references and patches the MOSS blocks for the
encoding pass. This file imports those modules from the loaded pack at run time; it copies none of them.

What this file adds is the read inside the blocks with one reader per box. SnapRef Moss reads every picture through
ONE softmax over all reference keys, so pictures of different characters blend (its README lists this as a known
limit). Here every picture gets its own reader and its own softmax, and the result of each read is multiplied by a
token mask of its box before the reads are summed:

    o = W_o(native + sum_i m_i r_i) + dW_o(sum_i m_i r_i)

m_i is 1 inside box i, 0 outside (grow / feather widen it, overlapping masks are divided so their sum stays at most
1) and times the picture's weight. Outside every box nothing is read. With one picture and a box over the whole
canvas the output is bit-identical to the SnapRef Moss node with that picture (checked 2026-12-05).

THIS FILE IS PARTLY A MODIFIED DERIVATIVE. Modified by joykst96, 2026.
_read_forward follows _read_forward in comfyui_nodes/snapref_moss/core/runtime.py of SnapRef (commit 24d0564,
Apache License 2.0, see LICENSE-snapref), and RegionReader.wrapper follows Reader.wrapper there.
Changed: a loop over the readers with one masked read each (instead of one read over all keys), the masks, the
caches held per node instead of the pack's single shared store, and the release of those caches on ComfyUI's unload.
The SnapRef parts stay under the Apache License 2.0; the changes are by joykst96. The adapter weights are not part of
this repository and are licensed separately by their authors.
"""

import logging
import math
import sys
import time
import types
import weakref

import torch

logger = logging.getLogger(__name__)
RUN_KEY = "kludge_snapref_moss_region"
WRAPPER_TYPE = "diffusion_model"
WRAPPER_KEY = "kludge_snapref_moss_region"
PACK_WRAPPER_KEY = "snapref_moss"           # the SnapRef Moss node's own wrapper (core/runtime.py WRAPPER_KEY)
MAX_REFERENCES = 4
_LIVE = weakref.WeakSet()                   # readers holding reference K/V on the device


# ---------------------------------------------------------------------------------------------------------------------
# The SnapRef Moss pack

_NEEDED = {
    "nodes": ("adapter_path", "adapter_files", "_prepare", "Picture"),
    "core.runtime": ("install", "Reader", "_Run", "_project_qkv", "_ref_heads", "_add_rows", "model_token", "ENC_KEY"),
    "core.attn": ("read_additive", "heads_merge"),
    "core.lora": ("add_delta",),
    "core.adapter": ("load",),
    "core.imaging": ("image_to_pil", "alpha_from_mask", "whiten_transparent"),
}


class _Pack:
    pass


def _pack():
    """The loaded SnapRef Moss modules (ComfyUI names a custom node module after its full path)."""
    found = {}
    for name, mod in list(sys.modules.items()):
        for part in _NEEDED:
            if name.endswith("snapref_moss." + part):
                found[part] = mod
    missing = [p for p in _NEEDED if p not in found]
    if missing:
        raise RuntimeError("SnapRef Moss Region needs the SnapRef Moss node pack (ArcAnima/SnapRef, "
                           "comfyui_nodes/snapref_moss) installed and loaded as custom_nodes/snapref_moss. "
                           f"Not found: {', '.join(missing)}")
    gone = [f"{p}.{a}" for p, names in _NEEDED.items() for a in names if not hasattr(found[p], a)]
    if gone:
        raise RuntimeError(f"SnapRef Moss Region: the installed SnapRef Moss pack has changed ({', '.join(gone)} "
                           "missing). This node was made for commit 24d0564; see https://github.com/joykst96/comfyui-kludge/blob/main/MAINTENANCE.md")
    p = _Pack()
    p.SN, p.RT, p.A, p.L = found["nodes"], found["core.runtime"], found["core.attn"], found["core.lora"]
    p.AD, p.IM = found["core.adapter"], found["core.imaging"]
    return p


# ---------------------------------------------------------------------------------------------------------------------
# Masks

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
# Block forward

def _install(dm, RT):
    """The pack's own block patch first (it serves the reference encoding), this one around it (idempotent)."""
    RT.install(dm)
    for block in dm.layers:
        if block.__dict__.get("_kmr_installed"):
            continue
        block._kmr_prev = block.__dict__["forward"]
        block.forward = types.MethodType(_region_forward, block)
        block._kmr_installed = True


def _region_forward(self, x, mod, pe, transformer_options={}, ref=None, ref_kv=None, kv_out=None, mask=None):
    to = transformer_options
    run = to.get(RUN_KEY) if to else None
    if run is None or to.get(run.p.RT.ENC_KEY) is not None:
        return self._kmr_prev(x, mod, pe, to, ref, ref_kv, kv_out, mask)
    rows = run.base.rows(x.shape[0], to)
    if rows is None:
        return self._kmr_prev(x, mod, pe, to, ref, ref_kv, kv_out, mask)
    if ref is not None or ref_kv is not None or kv_out is not None:
        raise RuntimeError("SnapRef Moss Region cannot read in a call that also carries ComfyUI's own reference "
                           "latents (an edit / reference conditioning). Use one or the other.")
    return _read_forward(self, run, rows, x, mod, pe, to, mask)


def _read_forward(block, run, rows, x, mod, pe, to, mask):
    """SnapRef Moss's _read_forward with one read per box: the base operations on the full batch; on the reading
    rows' image tokens each reader's read times its box mask, summed, goes into the output projection."""
    p = run.p
    C, row_scale = rows
    ops = run.ops
    i = block._srm_index
    H = block.num_heads
    HW = run.hw
    img = slice(0, HW)
    draw = run.draw.layer(i)

    y = ops.modulate(x, block.norm1, mod, 0)
    q, k, v = p.RT._project_qkv(block, y)
    q_t = p.L.add_delta(C.take(q)[:, :HW].clone(), C.take(y)[:, :HW], draw.get("q"))
    del y
    out = ops.attention(block, q, k, v, pe, to, mask=mask)
    del q, k, v
    q_th = ops.norm_rope_q(block, q_t, pe[:, :HW]).transpose(1, 2)
    del q_t
    r_sum = None
    for cache, m, bias in zip(run.caches, run.masks, run.biases):
        k_r, v_r = cache.keys_values(i)
        r = p.A.read_additive(q_th, p.RT._ref_heads(k_r, H, C.n), p.RT._ref_heads(v_r, H, C.n), run.lam[i], bias=bias)
        if row_scale is not None:
            r = r * row_scale.to(device=r.device, dtype=r.dtype).reshape(-1, 1, 1, 1)
        r = p.A.heads_merge(r) * m.to(r.dtype)
        r_sum = r if r_sum is None else r_sum + r
        del r
    o = block.proj["o"](p.RT._add_rows(out, r_sum, C, img))
    o = p.L.add_delta(o, r_sum, draw.get("o"), rows=C.rows_arg, tokens=img, x_selected=True)
    del out, r_sum
    x = ops.residual(x, o, mod, 2)
    del o
    y = ops.modulate(x, block.norm2, mod, 3)
    y = block.proj["ffn_up_gate"](y)
    return ops.residual(x, ops.linear_input_act(block.proj["ffn_down"], y, "situ"), mod, 5)


class _RegionRun:
    __slots__ = ("p", "base", "ops", "caches", "masks", "biases", "draw", "lam", "hw")

    def __init__(self, p, base, ops, caches, masks, biases, draw, lam, hw):
        self.p, self.base, self.ops, self.caches, self.masks, self.biases = p, base, ops, caches, masks, biases
        self.draw, self.lam, self.hw = draw, lam, hw


# ---------------------------------------------------------------------------------------------------------------------
# Readers

class RegionReader:
    """One SnapRef Moss Reader per picture (each encodes its own picture alone) and the box of each.
    The references' K/V are cached here, keyed like the pack's own cache, and released with ComfyUI's unload."""

    def __init__(self, readers, boxes, weights, canvas, grow, feather, uncond_scale):
        self.readers, self.boxes, self.weights, self.canvas = readers, boxes, weights, canvas
        self.grow, self.feather, self.uncond_scale = float(grow), float(feather), uncond_scale
        self._caches, self._key, self._masks = None, None, {}
        _LIVE.add(self)

    def release(self):
        self._caches, self._key, self._masks = None, None, {}

    def caches_for(self, dm, x, to, p):
        key = (p.RT.model_token(dm), self.readers[0]._weights_uuid(), str(x.device), x.dtype)
        if self._key != key:
            self.release()
            t0 = time.perf_counter()
            self._caches = [r.encode(dm, x.device, x.dtype, to) for r in self.readers]
            self._key = key
            logger.info("[SnapRef Moss Region] %d picture(s) encoded in %.2f s, keys %s, K/V %.0f MB",
                        len(self._caches), time.perf_counter() - t0, "+".join(str(c.total) for c in self._caches),
                        sum(c.nbytes for c in self._caches) / 2 ** 20)
        return self._caches

    def masks_for(self, H, W, device):
        key = (H, W, str(device))
        if key not in self._masks:
            cw, ch = self.canvas
            if abs(cw / ch - W / H) > 0.02:
                logger.warning("[SnapRef Moss Region] the boxes are for a %dx%d canvas but the latent is %dx%d tokens; "
                               "set width / height to the size of the image", cw, ch, W, H)
            raw = torch.stack([token_mask(b, cw, ch, H, W, self.grow, self.feather) for b in self.boxes])
            raw = raw / torch.clamp(raw.sum(0, keepdim=True), min=1.0)           # overlaps share
            self._masks[key] = [(m * w).to(device).reshape(1, H * W, 1) for m, w in zip(raw, self.weights)]
            logger.info("[SnapRef Moss Region] %dx%d tokens, box cover %s (grow %g, feather %g)", H, W,
                        ", ".join(f"{(m > 0).float().mean().item():.3f}" for m in raw), self.grow, self.feather)
        return self._masks[key]

    def wrapper(self, executor, x, timestep, context, transformer_options={}, **kwargs):
        cu = list(transformer_options.get("cond_or_uncond") or [0])
        if 0 not in cu and self.uncond_scale <= 0.0:
            return executor(x, timestep, context, transformer_options, **kwargs)
        if kwargs.get("ref_kv") is not None or len(kwargs.get("ref_latents") or ()) > 0:
            raise RuntimeError("SnapRef Moss Region cannot read in a call that also carries ComfyUI's own reference "
                               "latents (an edit / reference conditioning). Use one or the other.")
        p = _pack()
        dm = executor.class_obj
        _install(dm, p.RT)
        caches = self.caches_for(dm, x, transformer_options, p)
        for c in caches:
            c.rotate_to(float(context.shape[1]))
        r0 = self.readers[0]
        _read, draw, _role = r0.adapter.on(x.device, x.dtype)
        H, W = x.shape[-2], x.shape[-1]
        ops = r0._get_ops()
        base = p.RT._Run(ops, None, draw, None, None, H * W, self.uncond_scale)    # for its rows() only
        run = _RegionRun(p, base, ops, caches, self.masks_for(H, W, x.device),
                         [rd._bias(c) for rd, c in zip(self.readers, caches)], draw, r0._lam_on(x.device), H * W)
        to = dict(transformer_options)
        to[RUN_KEY] = run
        return executor(x, timestep, context, to, **kwargs)

    def patch(self, model_patcher, p):
        m = model_patcher.clone()
        _install(m.model.diffusion_model, p.RT)
        for key, what in ((PACK_WRAPPER_KEY, "a SnapRef Moss node"), (WRAPPER_KEY, "another SnapRef Moss Region node")):
            if m.wrappers.get(WRAPPER_TYPE, {}).get(key):
                m.remove_wrappers_with_key(WRAPPER_TYPE, key)
                logger.warning("[SnapRef Moss Region] the model already carried %s; this node replaces it. "
                               "Put every picture into this one node.", what)
        m.add_wrapper_with_key(WRAPPER_TYPE, WRAPPER_KEY, self.wrapper)
        w = m.wrappers[WRAPPER_TYPE]                    # outermost, as the pack does with its own wrapper
        m.wrappers[WRAPPER_TYPE] = {WRAPPER_KEY: w.pop(WRAPPER_KEY), **w}
        return m


def _hook_memory_release():
    """Drop the readers' K/V with ComfyUI's unload_all_models (Free model, /free) and a forced soft_empty_cache."""
    try:
        import comfy.model_management as mm
    except ImportError:
        return
    for name in ("unload_all_models", "soft_empty_cache"):
        orig = getattr(mm, name, None)
        if orig is None or getattr(orig, "_kludge_moss_region_hooked", False):
            continue

        def wrapped(*a, _orig=orig, _name=name, **k):
            if _name == "unload_all_models" or k.get("force") or (a and a[0]):
                for r in list(_LIVE):
                    r.release()
            return _orig(*a, **k)
        wrapped._kludge_moss_region_hooked = True
        setattr(mm, name, wrapped)


_hook_memory_release()


# ---------------------------------------------------------------------------------------------------------------------
# Node

def _adapter_choices():
    try:
        return _pack().SN.adapter_files()
    except Exception:  # noqa: BLE001 - shown in the list, the error comes when the node runs
        return ["install the SnapRef Moss node pack"]


class KludgeSnapRefMossRegion:
    @classmethod
    def INPUT_TYPES(cls):
        opt = {}
        for n in range(1, MAX_REFERENCES + 1):
            if n > 1:
                opt[f"image_{n}"] = ("IMAGE", {"tooltip": f"a picture of the character for box_{n}"})
            opt[f"mask_{n}"] = ("MASK", {"tooltip": f"mask of image_{n} as Load Image gives it (transparent = not read)"})
            if n > 1:
                opt[f"box_{n}"] = ("INT", {"default": n, "min": 1, "max": 64,
                                           "tooltip": f"number of the box for image_{n}, as in the Create Bounding Boxes preview"})
            opt[f"weight_{n}"] = ("FLOAT", {"default": 1.0, "min": 0.0, "max": 2.0, "step": 0.05,
                                            "tooltip": f"strength of image_{n} inside its box (1 = as trained, 0 = off)"})
        return {
            "required": {
                "model": ("MODEL",),
                "vae": ("VAE",),
                "adapter": (_adapter_choices(), {"tooltip": "SnapRef Moss adapter (models/snapref_moss)"}),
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
                "strength": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 2.0, "step": 0.05,
                                       "tooltip": "as on SnapRef Moss: 1 = as trained, 0 = off"}),
                "fidelity": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 1.0, "step": 0.05,
                                       "tooltip": "as on SnapRef Moss: lower gives the prompt more room"}),
                "grow": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 64.0, "step": 0.5,
                                   "tooltip": "widen every box by this many tokens (16 px each). Keep 0 when boxes "
                                              "touch: a wider box lets the neighbour's accessories leak in"}),
                "feather": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 64.0, "step": 0.5,
                                      "tooltip": "fade the read out over this many tokens outside the box. Keep 0 "
                                                 "when boxes touch"}),
                "background": (["auto", "remove", "keep"], {"tooltip": "as on SnapRef Moss (Advanced)"}),
            },
            "optional": opt,
        }

    RETURN_TYPES = ("MODEL",)
    FUNCTION = "apply"
    CATEGORY = "kludge"
    DESCRIPTION = ("SnapRef Moss with one character per layout box (Create Bounding Boxes -> MOSS-Image Layout Prompt): "
                   "each picture is read only inside its box, so different characters do not blend. Needs the "
                   "SnapRef Moss node pack.")

    @classmethod
    def IS_CHANGED(cls, background="auto", **kw):
        try:
            return "bg:" + str(int(bool(_pack().SN.matting.status()["ready"]))) if background != "keep" else "keep"
        except Exception:  # noqa: BLE001
            return ""

    def apply(self, model, vae, adapter, bboxes, width, height, image_1, box_1, strength, fidelity, grow, feather,
              background, **kw):
        p = _pack()
        boxes = box_list(bboxes)
        if not boxes:
            raise RuntimeError("SnapRef Moss Region: no boxes in bboxes")
        if float(strength) == 0.0:
            return (model,)
        ad = p.AD.load(p.SN.adapter_path(adapter))
        dm = model.model.diffusion_model
        if not hasattr(dm, "layers") or not hasattr(dm, "preprocess_refs"):
            raise RuntimeError("SnapRef Moss Region: this is not a MOSS-Image model")
        uncond = 1.0 - min(1.0, max(0.0, float(fidelity)))
        readers, regions, weights = [], [], []
        for n in range(1, MAX_REFERENCES + 1):
            image = image_1 if n == 1 else kw.get(f"image_{n}")
            weight = float(kw.get(f"weight_{n}", 1.0))
            bi = box_1 if n == 1 else int(kw.get(f"box_{n}", n))
            if image is None or weight <= 0.0:
                continue
            if not 1 <= bi <= len(boxes):
                raise RuntimeError(f"SnapRef Moss Region: box_{n} is {bi}, but there are {len(boxes)} boxes")
            b = boxes[bi - 1]
            if b.get("width", 0) <= 0 or b.get("height", 0) <= 0:
                raise RuntimeError(f"SnapRef Moss Region: box {bi} is empty")
            mask = kw.get(f"mask_{n}")
            rgb = p.IM.image_to_pil(image[0].detach().float().cpu().numpy())
            alpha, _note = p.IM.alpha_from_mask(None if mask is None else mask.detach().float().cpu().numpy(), rgb.size)
            if alpha is not None:
                rgb = p.IM.whiten_transparent(rgb, alpha)
            ref = p.SN._prepare(model, vae, dm, p.SN.Picture(rgb, alpha, 1.0, f"image_{n}"), background)
            readers.append(p.RT.Reader(ad, [ref], strength=float(strength), uncond_scale=uncond, base_model=model.model))
            regions.append(b)
            weights.append(weight)
            logger.info("[SnapRef Moss Region] image_%d -> box %d (x %s, y %s, %sx%s), weight %g; %s", n, bi, b["x"],
                        b["y"], b["width"], b["height"], weight, ref.note)
        if not readers:
            return (model,)
        rr = RegionReader(readers, regions, weights, (width, height), grow, feather, uncond)
        return (rr.patch(model, p),)
