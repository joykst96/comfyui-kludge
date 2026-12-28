"""SnapRef reference adapter for Anima, with a runtime that keeps int8 models and Block Compile fast.

Reads SnapRef weight files (format anima_ref_kv/1) and computes what the SnapRef node computes: the
reference picture runs once through the model with its own LoRA and every block's self-attention keys
and values are cached; target forwards then read those keys/values in self-attention, with the target
LoRA on.

THIS FILE IS A MODIFIED DERIVATIVE, not the original SnapRef node. Modified by joykst96, 2026.
Parts of this file follow SnapRef's ComfyUI node (comfyui_nodes/snapref/__init__.py in
https://github.com/ArcAnima/SnapRef, Apache License 2.0, see LICENSE-snapref): the weight file
loading and FP8 restore (_Adapter), the 2.9B block table, the RoPE positions and the forward of the
reference stream (_rope, _encode_reference), the reference image sizing and stitching (_encode_image,
_stitch), the cache key (_ref_digest; here _digest, and _model_token), parking the cache on the CPU between runs and joining several
references block by block (_RefSet, _concat_kv), the wrapper's structure (_make_wrapper,
_outer_sample_wrapper), the weight file list (_adapter_files), the node inputs, the branch LoRA format (v2s), the meaning of mode /
strength / weights / fidelity, the mode labels (simple.py MODES), the two-character modes (duo, char_duo:
DUO_OF, row_mode, check_duo; here _DUO_OF, _Adapter.row_mode), and from its Mix (mix_rules.py) the
depth from which a style picture mixed with other modes is read (STYLE_FROM, first_block; here
_STYLE_FROM, _style_start) and keeping its keys/values from that depth on only (record_from; here start). Here style references are put last and early blocks read a prefix of the
keys; Mix leaves them out of the attention call.
Changed here: how the model is patched and how the target forward runs.

  1. The target LoRA is merged into the weights as an ordinary ComfyUI LoRA patch. SnapRef adds it with
     forward hooks on 112 Linears in every model call, which is slow on int8 models.
  2. A cond+uncond batch stays one model call. SnapRef splits it into two batch-1 calls so that only
     cond reads the reference; int8 models lose much of their speed that way. Here only self-attention
     is split by row.
  3. The reference is encoded with the uncompiled blocks (block._orig_mod) under hooks that exist only
     for that pass: reference LoRA minus target LoRA, because the weights already hold the target LoRA.
  4. The self-attention patch is one class-level function; per-block data are module attributes with
     the same types and constants on every block, so torch.compile shares one compiled block between
     all blocks instead of hitting its recompile limit. compute_attention is patched as well, for nodes
     that put their own forward on the attention instances (Anima Role Ref KV): their forward still
     reaches it, so SnapRef works next to them.
  5. strength, reference weights and fidelity are an additive attention mask on the reference keys,
     passed to the model's own attention function (Comfy Kitchen takes float masks).
  6. Mode-gated branch LoRAs (v2s: mode style; v3: the two-character mode "duo") are read as SnapRef reads
     them. Branches of the reference stream are added to the hooks of the reference pass. A branch of the
     target stream (v3's duo_tgt) must act only on the batch rows that read the reference, so it cannot be
     merged into the weights: during a model call the four Linears of every self-attention are swapped for
     a wrapper (_RowLora) that adds the branch to those rows. SnapRef does this with masked forward hooks.
  7. Not in SnapRef: per-box reading (Anima SnapRef Region, below). The image queries are grouped by the boxes
     they are in, and each group attends to the keys of its boxes' references only (one call per group; the
     same as a -inf mask on the other references' keys, which Comfy Kitchen computes about 3x slower).
Not ported: ref_guidance (with its APG correction, which SnapRef credits to ElectronGirl's
ComfyUI-Anima-Ref-Adapter, Apache-2.0), use_batch, the picture picker node.

The SnapRef parts stay under the Apache License 2.0; the changes are by joykst96. The SnapRef
repository has no NOTICE file and no copyright line in the node's source, so there is none to repeat.
The adapter weights are not covered by the code license: they are a derivative of the CircleStone
Model, under the CircleStone Labs Non-Commercial License, and are not part of this repository.
"""

import hashlib
import json
import logging
import math
import uuid

import torch
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import load_file

import comfy.ldm.cosmos.predict2 as predict2
import comfy.ldm.modules.attention
import comfy.patcher_extension
import comfy.utils
import folder_paths
from comfy.weight_adapter.lora import LoRAAdapter

logger = logging.getLogger(__name__)

KEY = "kludge_snapref"
REGION_KEY = "kludge_snapref_region"   # transformer option set by Anima SnapRef Region
_BRANCH_PREFIX = "anima_ref_kv.branch."
# Anima-2.9B inserts these blocks into the 28-block base
_INSERTED_29B = frozenset((2, 5, 8, 11, 14, 17, 21, 24, 27, 30, 33, 36))
_adapters = {}
_cache = {}   # key -> _RefSet, most recently used last; at most two, of one reference set (see _make_wrapper)
_state = {"patched": False, "patches_uuid": None}


# ---------------------------------------------------------------------------------------------------
# self-attention patch

def _attend(attn, q, k, v, bias, transformer_options):
    """q, k, v [B, S, heads, dim] -> [B, S, heads * dim]. bias: None, or [B or 1, 1, 1, reference tokens],
    added to the attention logits of the reference keys (the first keys of k)."""
    if bias is None:
        return attn.attn_op(q, k, v, transformer_options=transformer_options, preferred_attention=attn.comfy_attention)
    mask = F.pad(bias.to(q.dtype), (0, k.shape[1] - bias.shape[-1]))
    return predict2.optimized_attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), q.shape[-2], mask=mask,
                                        skip_reshape=True, preferred_attention=attn.comfy_attention,
                                        transformer_options=transformer_options)


def _attend_refs(self, q, k, v, k_r, v_r, bias, transformer_options):
    """Attention over [reference keys, k]. q, k, v [B, S, heads, dim]; k_r, v_r [1, R, heads, dim]; bias None or
    [B or 1, 1, 1, R]. With boxes (self._ksr_region: [(query indices, reference key indices or None)], see
    _region_groups) each group of queries reads only the references of its boxes; None = no reference."""
    groups = self._ksr_region   # class default None (see _patch_attention)
    b = q.shape[0]
    if groups is None:
        return _attend(self, q, torch.cat([k_r.expand(b, -1, -1, -1).to(k.dtype), k], dim=1),
                       torch.cat([v_r.expand(b, -1, -1, -1).to(v.dtype), v], dim=1), bias, transformer_options)
    if sum(idx.shape[0] for idx, _ in groups) != q.shape[1]:   # a token in no group would be left unwritten
        raise RuntimeError(f"Anima SnapRef Region: the boxes cover a {q.shape[1]}-token image as "
                           f"{sum(idx.shape[0] for idx, _ in groups)} tokens; please report this with the image size")
    out = None
    for idx, kidx in groups:
        qi = q.index_select(1, idx)
        if kidx is None:
            o = _attend(self, qi, k, v, None, transformer_options)
        else:
            kg = k_r.index_select(1, kidx).expand(b, -1, -1, -1).to(k.dtype)
            vg = v_r.index_select(1, kidx).expand(b, -1, -1, -1).to(v.dtype)
            o = _attend(self, qi, torch.cat([kg, k], dim=1), torch.cat([vg, v], dim=1),
                        None if bias is None else bias.index_select(-1, kidx), transformer_options)
        if out is None:
            out = o.new_empty((b, q.shape[1], o.shape[-1]))
        out.index_copy_(1, idx, o)
    return out


def _attention_forward(self, x, context=None, rope_emb=None, transformer_options={}):
    state = self._ksr_state   # class default None (see _patch_attention)
    if state is None:
        return _orig_attention_forward(self, x, context, rope_emb=rope_emb, transformer_options=transformer_options)
    q, k, v = self.compute_qkv(x, context, rope_emb=rope_emb, transformer_options=transformer_options)
    if state == "record":   # reference pass (uncompiled blocks); _compute_attention records k, v
        return self.compute_attention(q, k, v, transformer_options=transformer_options)
    return _read(self, q, k, v, transformer_options)


def _read(self, q, k, v, transformer_options):
    """Target pass over the whole batch: the reference keys/values in front of k, v (which may already carry another
    node's reference tokens: the bias covers the first keys only)."""
    k_r, v_r = self._ksr_k, self._ksr_v   # [1, reference tokens, heads, dim]
    bias = self._ksr_bias
    n = self._ksr_split   # rows [0, n) and [n, B) are the two groups; 0 = every row reads the reference
    b = q.shape[0]
    if n == 0:
        out = _attend_refs(self, q, k, v, k_r, v_r, bias, transformer_options)
        return self.output_dropout(self.output_proj(out))
    if self._ksr_ref_last:
        plain, ref = slice(0, n), slice(n, b)
    else:
        ref, plain = slice(0, n), slice(n, b)
    out_ref = _attend_refs(self, q[ref], k[ref], v[ref], k_r, v_r, bias, transformer_options)
    out_plain = _attend(self, q[plain], k[plain], v[plain], None, transformer_options)
    out = torch.cat([out_plain, out_ref] if self._ksr_ref_last else [out_ref, out_plain], dim=0)
    return self.output_dropout(self.output_proj(out))


def _compute_attention(self, q, k, v, transformer_options={}):
    """compute_attention, for another node's forward on this module.

    A node can put its own forward on the attention *instances* (Anima Role Ref KV does, on every block, and keeps
    it there); that hides the class-level _attention_forward for the rest of the session. Such a forward still ends in
    compute_attention, so the reference is recorded and read here as well. Our own forward reaches this only in the
    record pass."""
    state = self._ksr_state
    if state is None:
        return _orig_compute_attention(self, q, k, v, transformer_options=transformer_options)
    # the stock forward hands q, k, v over in single-owner containers (ComfyUI 0.45); this call owns them
    q, k, v = (t.take() if isinstance(t, _Container) else t for t in (q, k, v))
    if state == "record":
        if k.shape[1] != q.shape[1]:
            raise RuntimeError("SnapRef (kludge): another node added keys to self-attention while SnapRef encoded its "
                               "reference. Put SnapRef before that node in the model chain.")
        self._ksr_rec = (k, v)
        return _orig_compute_attention(self, q, k, v, transformer_options=transformer_options)
    if q.shape[0] == self._ksr_rows:
        return _read(self, q, k, v, transformer_options)
    # The other node split the batch into groups itself (Role Ref KV with "cond only": one call for the rows that
    # read its reference, one for the rest). Rows it gave extra keys are taken as the positive rows.
    if isinstance(self.output_proj, _RowLora):
        raise RuntimeError("SnapRef (kludge): two_characters does not work with a node that runs self-attention on a "
                           "part of the batch (Anima Role Ref KV with cond only). Turn one of the two off.")
    positive = k.shape[1] > q.shape[1]
    if self._ksr_split and not positive:
        return _orig_compute_attention(self, q, k, v, transformer_options=transformer_options)
    bias = self._ksr_bias
    if bias is not None and bias.shape[0] > 1:   # fidelity < 1: one bias per row, the same within each kind
        r = self._ksr_rowsel[0 if positive else 1]
        bias = bias[r:r + 1]
    out = _attend_refs(self, q, k, v, self._ksr_k, self._ksr_v, bias, transformer_options)
    return self.output_dropout(self.output_proj(out))


_orig_attention_forward = predict2.Attention.forward
_orig_compute_attention = predict2.Attention.compute_attention
_Container = getattr(comfy.ldm.modules.attention, "AttentionTensorContainer", ())   # () = none in older ComfyUI
# DIFFUSION_MODEL wrappers that must run inside SnapRef's: their per-call state (extra keys, LoRA hooks) must not be
# active while SnapRef encodes its reference with the model's blocks
_RUN_INSIDE = ("anima_role_ref_kv",)


def _patch_attention():
    """Class-level patch, installed on first use. A module whose _ksr_state is None (the class default) runs the
    original forward.

    Blocks that torch.compile compiled before this point (a generation without this node earlier in the session)
    have the original forward inlined and no guard that notices the replacement: they would keep running without
    ever reading the reference, with no error or warning. Dropping the compiled code makes them compile again."""
    if not _state["patched"]:
        for name in ("_ksr_state", "_ksr_rec", "_ksr_k", "_ksr_v", "_ksr_bias", "_ksr_region"):
            setattr(predict2.Attention, name, None)
        predict2.Attention._ksr_split = 0
        predict2.Attention._ksr_ref_last = True
        predict2.Attention._ksr_rows = 0
        predict2.Attention._ksr_rowsel = (0, 0)
        predict2.Attention.forward = _attention_forward
        predict2.Attention.compute_attention = _compute_attention
        _state["patched"] = True
        torch.compiler.reset()
        logger.info("KludgeAnimaSnapRef: self-attention patch installed, compiled blocks will compile again")


# ---------------------------------------------------------------------------------------------------
# weight file

class _Adapter:
    def __init__(self, path):
        tensors = load_file(path)
        with safe_open(path, "pt") as handle:
            md = handle.metadata() or {}
        self.path = path
        self.meta = json.loads(md.get("snapref") or md.get("anima_ref_kv") or "{}")
        if self.meta.get("format") != "anima_ref_kv/1":
            raise ValueError(f"{path} is not a SnapRef (anima_ref_kv/1) weight file")
        self.ref_t = int(self.meta.get("ref_t", 10))
        self.modes = list(self.meta.get("modes", ["cs"]))
        self.mode_embed = tensors.get("anima_ref_kv.mode_embed")
        self.lora = {}   # module name -> stream ("ref" / "tgt") -> (down, up, scale)
        for key in tensors:
            if not key.endswith(".lora_down"):
                continue
            root = key[: -len("lora_down")]
            _, stream, name = root[:-1].split(".", 2)
            down, up = (self._restore(tensors, root + n) for n in ("lora_down", "lora_up"))
            self.lora.setdefault(name, {})[stream] = (down, up, float(tensors[root + "alpha"]) / down.shape[0])
        # mode-gated branch LoRAs (v2s and later): anima_ref_kv.branch.<branch>.<module>.down / up / alpha, described
        # in the metadata as branches.<branch> = {stream, modes, combine, ...}. A branch runs only in its modes.
        self.branches = {}   # branch -> {"stream", "combine", "modes", "modules": {module name: (down, up, scale)}}
        specs = self.meta.get("branches") or {}
        for key in tensors:
            if not (key.startswith(_BRANCH_PREFIX) and key.endswith(".down")):
                continue
            root = key[: -len("down")]
            branch, name = root[len(_BRANCH_PREFIX):-1].split(".", 1)
            if branch not in specs:
                raise ValueError(f"{path}: branch {branch} has weights but no metadata")
            spec = specs[branch]
            down, up = (self._restore(tensors, root + n) for n in ("down", "up"))
            entry = self.branches.setdefault(branch, {"stream": spec.get("stream"), "combine": spec.get("combine", "add"),
                                                      "modes": list(spec.get("modes") or []), "modules": {}})
            entry["modules"][name] = (down, up, float(tensors[root + "alpha"]) / down.shape[0])
        self.branches = {b: self.branches[b] for b in specs if b in self.branches}   # metadata order
        modules = set(self.lora).union(*(b["modules"] for b in self.branches.values()))
        self.block_indices = {int(n.split(".")[1]) for n in modules if n.startswith("blocks.")}

    @staticmethod
    def row_mode(mode):
        """The mode whose mode_embed row a reference is encoded with: its own, except char_duo (the char row)."""
        return "char" if mode == "char_duo" else mode

    def branches_for(self, mode, label):
        """-> (reference-stream branches, target-stream branches) of this mode; ([], []) for cs / char, which never
        fail. Any other mode must exist in the file with its mode_embed row and a branch. char_duo (Character with
        two characters on) runs the branches of duo with the char row."""
        if mode in ("cs", "char"):
            return [], []
        key, row = ("duo" if mode == "char_duo" else mode), self.row_mode(mode)
        active = [b for b in self.branches.values() if key in b["modes"]]
        if key not in self.modes or row not in self.modes or self.mode_embed is None \
                or self.mode_embed.shape[0] <= self.modes.index(row) or not active:
            if key == "duo":
                raise ValueError(f"SnapRef (kludge): {label} has no two-character branch (its modes: "
                                 f"{', '.join(self.modes)}). Turn two_characters off, or use weights that have one "
                                 "(snapref_v3 or later).")
            raise ValueError(f"SnapRef (kludge): {label} has no '{mode}' mode (its modes: {', '.join(self.modes)}). "
                             "Style mode needs weights with a style branch, such as snapref_v2s_pre1.")
        for b in active:
            if b["stream"] not in ("ref", "tgt") or b["combine"] != "add":
                raise ValueError(f"SnapRef (kludge): {label} uses a {b['stream']}-stream / {b['combine']} branch in mode "
                                 f"'{mode}', which this node does not support. Use the SnapRef node for it.")
        return [b for b in active if b["stream"] == "ref"], [b for b in active if b["stream"] == "tgt"]

    @staticmethod
    def _restore(tensors, key):
        """float32 matrix; FP8 files carry a per-row float32 <key>_scale."""
        w = tensors[key].float()
        if key + "_scale" in tensors:
            w = w * tensors[key + "_scale"]
        return w


def _block_map(indices, dm):
    if not indices:
        raise ValueError("SnapRef weight file has no diffusion block weights")
    blocks = len(dm.blocks)
    if max(indices) + 1 == blocks:
        return tuple(range(blocks))
    if blocks == 40 and set(indices) == set(range(28)):
        return tuple(i for i in range(40) if i not in _INSERTED_29B)
    raise ValueError(f"SnapRef weights cover {max(indices) + 1} blocks but the model has {blocks}. "
                     "Only the native layout and Anima-2.9B's 28-to-40 expansion are supported.")


def _lora_sets(ad, block_map, branches=()):
    """-> (weight patches for the target LoRA, {module name: (down, up)} for the reference pass).
    The reference pass runs on weights that already hold the target LoRA, so its delta is ref - tgt, plus the
    reference-stream branches of the mode (style)."""
    patches, ref_lora = {}, {}
    # one shared set, as for the patches of one LoRA file: 2.9B LoRA Remap then sees a single LoRA that reaches
    # block 39 on a 2.9B model and leaves it alone, wherever it is placed
    loaded_keys = set()
    names = list(ad.lora) + sorted({n for b in branches for n in b["modules"]} - set(ad.lora))
    for name in names:
        streams = ad.lora.get(name, {})
        downs, ups = [], []
        if "ref" in streams:
            down, up, scale = streams["ref"]
            downs.append(down)
            ups.append(up * scale)
        for b in branches:
            if name in b["modules"]:
                down, up, scale = b["modules"][name]
                downs.append(down)
                ups.append(up * scale)
        if name.startswith("blocks."):
            _, index, suffix = name.split(".", 2)
            name = f"blocks.{block_map[int(index)]}.{suffix}"
        if "tgt" in streams:
            down, up, scale = streams["tgt"]
            patches[f"diffusion_model.{name}.weight"] = LoRAAdapter(loaded_keys, (up, down, scale * down.shape[0], None, None, None))
            downs.append(down)
            ups.append(-up * scale)
        ref_lora[name] = (torch.cat(downs, dim=0), torch.cat(ups, dim=1))
    return patches, ref_lora


_TGT_LINEARS = ("q_proj", "k_proj", "v_proj", "output_proj")


def _tgt_sets(branches, block_map, label):
    """Target-stream branches -> {block index: {Linear name: (down, up)}} (float32, scale folded into up), or None.
    Only the Linears of self-attention can carry one here (v3's duo_tgt has exactly these)."""
    parts = {}
    for b in branches:
        for name, (down, up, scale) in b["modules"].items():
            path = name.split(".")
            if len(path) != 4 or path[0] != "blocks" or path[2] != "self_attn" or path[3] not in _TGT_LINEARS:
                raise ValueError(f"SnapRef (kludge): {label} has a target branch on {name}, which this node does not "
                                 "support. Use the SnapRef node for it.")
            parts.setdefault(block_map[int(path[1])], {}).setdefault(path[3], []).append((down, up * scale))
    return {i: {n: (torch.cat([d for d, _ in dus], dim=0), torch.cat([u for _, u in dus], dim=1)) for n, dus in per.items()}
            for i, per in parts.items()} or None


class _RowLora(torch.nn.Module):
    """A Linear of the target self-attention plus a LoRA delta on the batch rows that read the reference. Stands in
    for the Linear during a model call (_make_wrapper), so the model's own forward, another node's forward and a
    compiled block all go through it. split / ref_last as on the attention (_read): 0 = every row."""

    def __init__(self, inner, down, up):
        super().__init__()
        self.inner, self.down, self.up = inner, down, up
        self.split, self.ref_last = 0, True

    def forward(self, x):
        out = self.inner(x)
        n = self.split
        down, up = self.down.to(x.dtype), self.up.to(x.dtype)
        if n == 0:
            return out + F.linear(F.linear(x, down), up)
        if self.ref_last:
            return torch.cat([out[:n], out[n:] + F.linear(F.linear(x[n:], down), up)], dim=0)
        return torch.cat([out[:n] + F.linear(F.linear(x[:n], down), up), out[n:]], dim=0)


_row_loras = {}   # (adapter path, model token, device, dtype) -> [per block {Linear name: _RowLora}]


def _tgt_modules(ad, tgt, attns, dm, x):
    """The _RowLora of every Linear with a target branch, built once per model and rebuilt for a Linear that another
    node has replaced since."""
    key = (ad.path, _model_token(dm), x.device, x.dtype)
    per_block = _row_loras.get(key)
    if per_block is None:
        _row_loras.clear()
        per_block = _row_loras[key] = [{} for _ in attns]
    for i, attn in enumerate(attns):
        for name, (down, up) in (tgt.get(i) or {}).items():
            inner = getattr(attn, name)
            if isinstance(inner, _RowLora):   # left behind by a call that could not restore it
                inner = inner.inner
            mod = per_block[i].get(name)
            if mod is None or mod.inner is not inner:
                per_block[i][name] = _RowLora(inner, down.to(x.device, x.dtype), up.to(x.device, x.dtype))
    return per_block


# ---------------------------------------------------------------------------------------------------
# reference encoding

def _rope(pe, t, h, w):
    """VideoRopePosition3DEmb for explicit per-token positions."""
    def rot(pos, freqs):
        angle = torch.outer(pos.float(), freqs)
        return torch.stack([angle.cos(), -angle.sin(), angle.sin(), angle.cos()], dim=-1)
    dev = t.device
    emb = torch.cat([rot(t, 1.0 / ((10000.0 * pe.t_ntk_factor) ** pe.dim_temporal_range.to(dev))),
                     rot(h, 1.0 / ((10000.0 * pe.h_ntk_factor) ** pe.dim_spatial_range.to(dev))),
                     rot(w, 1.0 / ((10000.0 * pe.w_ntk_factor) ** pe.dim_spatial_range.to(dev)))], dim=-2)
    return emb.reshape(*emb.shape[:-1], 2, 2).float()


@torch.no_grad()
def _encode_reference(ad, dm, ref_lora, ref, context, target_hw, mode, start=0):
    """Per-block (k, v) of one reference latent: sigma 0, RoPE frame ref_t centred on the target. None for the blocks
    before start, which never read this reference (_style_start): 10 of 28 blocks of a mixed style picture."""
    blocks = [getattr(b, "_orig_mod", b) for b in dm.blocks]   # never the compiled ones
    x_emb, _, _ = dm.prepare_embedded_sequence(ref, fps=None, padding_mask=None)
    _, _, hp, wp, _ = x_emb.shape
    h0 = round((target_hw[0] // 2) / 2 - hp / 2)
    w0 = round((target_hw[1] // 2) / 2 - wp / 2)
    hh, ww = torch.meshgrid(torch.arange(hp, device=ref.device) + h0, torch.arange(wp, device=ref.device) + w0, indexing="ij")
    rope = _rope(dm.pos_embedder, torch.full_like(hh, ad.ref_t).flatten(), hh.flatten(), ww.flatten())
    t_emb, adaln = dm.t_embedder[1](dm.t_embedder[0](torch.zeros(ref.shape[0], 1, device=ref.device)).to(x_emb.dtype))
    t_emb = dm.t_embedding_norm(t_emb)
    row = ad.row_mode(mode)
    if ad.mode_embed is not None and row in ad.modes:
        t_emb = t_emb + ad.mode_embed[ad.modes.index(row)].to(t_emb)[None, None, :]
    handles = []
    for name, (down, up) in ref_lora.items():
        if name.startswith("blocks."):
            _, index, suffix = name.split(".", 2)
            module = blocks[int(index)].get_submodule(suffix)
        else:
            module = dm.get_submodule(name)

        # on the GPU only for its own Linear (called once per reference): all of them together are 0.4-0.5 GB, on top
        # of the keys/values at the end of the pass
        def hook(mod, args, out, _down=down, _up=up, _to=(ref.device, x_emb.dtype)):
            return out + F.linear(F.linear(args[0], _down.to(*_to)), _up.to(*_to))
        handles.append(module.register_forward_hook(hook))
    attns = [b.self_attn for b in blocks]
    for attn in attns:
        attn._ksr_state = "record"
    try:
        # fp32 residual stream under fp16 compute, as the model's own forward does
        x = x_emb.float() if x_emb.dtype == torch.float16 else x_emb
        for i, block in enumerate(blocks):
            x = block(x, t_emb, context, rope_emb_L_1_1_D=rope.unsqueeze(1).unsqueeze(0), adaln_lora_B_T_3D=adaln,
                      extra_per_block_pos_emb=None, transformer_options={})
            if i < start:
                attns[i]._ksr_rec = None
        return [attn._ksr_rec for attn in attns]
    finally:
        for attn in attns:
            attn._ksr_state = None
            attn._ksr_rec = None
        for handle in handles:
            handle.remove()


def _encode_image(model, vae, image, megapixels):
    """One image [1, H, W, C] -> model-space latent [1, 16, 1, h, w], shrunk (never enlarged) to megapixels."""
    pixels = image[:1].movedim(-1, 1)
    h, w = pixels.shape[-2:]
    s = min(1.0, (megapixels * 1024 * 1024 / (w * h)) ** 0.5)
    width, height = max(16, int(w * s) // 16 * 16), max(16, int(h * s) // 16 * 16)
    pixels = comfy.utils.common_upscale(pixels, width, height, "lanczos", "disabled").movedim(1, -1)
    latent = vae.encode(pixels[..., :3])
    if latent.ndim == 4:
        latent = latent.unsqueeze(2)
    return model.get_model_object("process_latent_in")(latent), (width, height)


def _stitch(refs):
    """Side by side at the first image's height."""
    h = refs[0].shape[1]
    parts = []
    for px in refs:
        c = px[..., :3].movedim(-1, 1)
        w = max(1, round(c.shape[-1] * h / c.shape[-2]))
        parts.append(comfy.utils.common_upscale(c, w, h, "lanczos", "disabled").movedim(1, -1))
    return torch.cat(parts, dim=2)


class _RefSet:
    """Per-block (k, v) of the references for one target size. On the GPU only while it is being read: between
    sampling runs it waits on the CPU, so that it takes no GPU memory from VAE decode or other workflows. The
    CPU copy is made once and kept (the keys/values never change)."""

    def __init__(self, kv, sizes):
        self.kv, self.sizes, self.cpu = kv, sizes, None   # sizes: tokens per reference

    def load(self, device):
        if self.kv is None:
            self.kv = [(k.to(device), v.to(device)) for k, v in self.cpu]
        return self.kv

    def park(self):
        if self.kv is None:
            return
        if self.cpu is None:
            cpu = []
            for i, (k, v) in enumerate(self.kv):   # block by block, freeing the GPU side as it goes
                cpu.append((k.cpu(), v.cpu()))
                self.kv[i] = k = v = None
            self.cpu = cpu
        self.kv = None


def _concat_kv(records):
    """[reference][block] (k, v) or None (a reference this block does not read) -> [block] (k, v). Frees the parts of
    each block once they are joined, so the peak is one block above the total instead of twice the total."""
    if len(records) == 1:
        return records[0]
    out = []
    for i in range(len(records[0])):
        parts = [r[i] for r in records if r[i] is not None]
        out.append(parts[0] if len(parts) == 1 else tuple(torch.cat([p[j] for p in parts], dim=1) for j in (0, 1)))
        for r in records:
            r[i] = None
    return out


def _digest(ref_latents, ref_cond, mode):
    h = hashlib.sha1(mode.encode())
    for t in [*ref_latents, ref_cond[0]]:
        t = t.detach().float().cpu().contiguous()
        h.update(str(tuple(t.shape)).encode())
        h.update(t.numpy().tobytes())
    return h.hexdigest()


def _model_token(dm):
    token = getattr(dm, "_ksr_token", None)
    if token is None:
        token = dm._ksr_token = uuid.uuid4().hex
    return token


# ---------------------------------------------------------------------------------------------------
# model wrappers

def _apply_model_wrapper(executor, *args, **kwargs):
    # the weights the reference will be encoded with: another LoRA set must not reuse the cached keys/values
    patcher = getattr(executor.class_obj, "current_patcher", None)
    _state["patches_uuid"] = getattr(patcher, "patches_uuid", None)
    return executor(*args, **kwargs)


# Mixed modes: a style picture is read only from this fraction of the model's depth on (block 10 of 28, 14 of 40),
# as the SnapRef node's Mix does (mix_rules.STYLE_FROM, measured there on snapref_v2s_pre1: the style arrives through
# the later blocks, the character holds as well). One mode alone reads in every block, as trained.
_STYLE_FROM = 10 / 28


def _style_start(modes, blocks):
    """First block that reads the style pictures: 0 unless style is mixed with another mode."""
    if "style" not in modes or all(m == "style" for m in modes):
        return 0
    return min(max(math.floor(_STYLE_FROM * blocks + 0.5), 0), blocks - 1)


def _box_tokens(box, canvas_w, canvas_h, lh, lw, th, tw, grow):
    """(th * tw,) bool in the model's row-major token order: tokens whose centre is in the box widened by grow
    tokens. lh, lw: the image in token units (latent / patch, may end in .5); th, tw: the token grid (rounded up:
    the model pads an odd latent by one row / column at the bottom / right)."""
    x0, x1 = box["x"] / canvas_w * lw, (box["x"] + box["width"]) / canvas_w * lw
    y0, y1 = box["y"] / canvas_h * lh, (box["y"] + box["height"]) / canvas_h * lh
    cy = torch.arange(th, dtype=torch.float32) + 0.5
    cx = torch.arange(tw, dtype=torch.float32) + 0.5
    iy = (cy >= y0 - grow) & (cy <= y1 + grow)
    ix = (cx >= x0 - grow) & (cx <= x1 + grow)
    return (iy[:, None] & ix[None, :]).reshape(-1)


def _region_groups(region, slots, sizes, modes, lh, lw, th, tw, device):
    """Per-box reading: (groups for the blocks that read every reference, groups for the blocks before the style
    start). A group is (query token indices, reference key indices or None): the queries that lie in the same set
    of boxes, and the keys of the references given to those boxes (box 0 = everywhere). (None, None) when every
    picture is read everywhere (all 0 or boxes over the whole image): the same as without the node."""
    if slots is None:
        raise RuntimeError("Anima SnapRef Region: does not work with multi_layout stitch (the pictures become one "
                           "reference); use separate")
    boxes, assign = region["boxes"], region["assign"]
    (cw, ch), grow = region["canvas"], region["grow"]
    if abs(cw / ch - lw / lh) > 0.02:
        logger.warning("Anima SnapRef Region: the boxes are for a %dx%d canvas, the image has %dx%d tokens; give "
                       "the box node and Anima SnapRef Region the image's width and height", cw, ch, tw, th)
    inside = []
    for slot in slots:
        bi = assign[slot - 1]
        if bi == 0:
            inside.append(torch.ones(th * tw, dtype=torch.bool))
            continue
        if bi > len(boxes):
            raise RuntimeError(f"Anima SnapRef Region: box_{slot} is {bi}, but there are {len(boxes)} boxes")
        b = boxes[bi - 1]
        if b.get("width", 0) <= 0 or b.get("height", 0) <= 0:
            raise RuntimeError(f"Anima SnapRef Region: box {bi} is empty")
        inside.append(_box_tokens(b, cw, ch, lh, lw, th, tw, grow))
    logger.info("Anima SnapRef Region: %dx%d tokens; %s", tw, th, ", ".join(
        f"image_{slot} -> " + ("everywhere" if assign[slot - 1] == 0 else
                               f"box {assign[slot - 1]} ({m.float().mean().item():.0%} of the image)")
        for slot, m in zip(slots, inside)))
    if all(m.all() for m in inside):   # every picture everywhere: SnapRef's own read, no groups
        return None, None
    sig = torch.zeros(th * tw, dtype=torch.long)
    for i, m in enumerate(inside):
        sig |= m.long() << i
    starts = [sum(sizes[:i]) for i in range(len(sizes))]
    full, lead = [], []
    for s in torch.unique(sig).tolist():
        idx = (sig == s).nonzero().squeeze(1).to(device)
        refs = [i for i in range(len(sizes)) if s & (1 << i)]
        for out, keep in ((full, refs), (lead, [i for i in refs if modes[i] != "style"])):
            sel = [torch.arange(starts[i], starts[i] + sizes[i]) for i in keep]
            out.append((idx, torch.cat(sel).to(device) if sel else None))
    return full, lead


def _make_wrapper(ad, ref_loras, ref_latents, ref_cond, modes, biases, in_uncond, uncond_bias, slots=None, tgt=None):
    """modes: the mode each reference is encoded in; ref_loras: {mode: reference-pass LoRA}.
    biases: logit bias per reference (strength + log weight). in_uncond: every row reads the reference.
    uncond_bias: None, or the extra bias with which the negative rows read it (fidelity < 1).
    slots: the picture input (1 = image, 2 = image_2, ...) of each reference, for Anima SnapRef Region; None after
    stitching. tgt: None, or the target-stream branch (_tgt_sets), on for the rows that read the reference.
    Style references come after the others when modes are mixed (apply), so a block before the style start reads (and
    keeps) a prefix of the keys."""
    if any(a == "style" and b != "style" for a, b in zip(modes, modes[1:])):
        raise RuntimeError("SnapRef (kludge): style references must come last when modes are mixed")
    digest = _digest(ref_latents, ref_cond, "|".join(modes))
    region_cache = {}

    def wrapper(executor, x, timesteps, context, fps=None, padding_mask=None, **kwargs):
        dm = executor.class_obj
        options = kwargs.get("transformer_options", {})
        key = (digest, _model_token(dm), _state["patches_uuid"], tuple(x.shape[-2:]), x.dtype, x.device)
        refs = _cache.get(key)
        if refs is None or next(reversed(_cache)) != key:
            # another target size of the same references (SPEED's low-resolution stage, a hires pass) is kept on
            # the CPU; a set of other references, weights or model is not read again and is dropped
            for other in list(_cache):
                if other[:3] != key[:3]:
                    del _cache[other]
                else:
                    _cache[other].park()
        if refs is None:
            while len(_cache) > 1:
                del _cache[next(iter(_cache))]
            cross, meta = ref_cond
            ids, weights = meta.get("t5xxl_ids"), meta.get("t5xxl_weights")
            ctx = dm.preprocess_text_embeds(cross.to(x.device, x.dtype),
                                            None if ids is None else ids.unsqueeze(0).to(x.device),
                                            None if weights is None else weights.unsqueeze(0).unsqueeze(-1).to(x.device, x.dtype))
            start = _style_start(modes, len(dm.blocks))
            records = [_encode_reference(ad, dm, ref_loras[mode], lat.to(x.device, x.dtype), ctx, tuple(x.shape[-2:]), mode,
                                         start if mode == "style" else 0)
                       for lat, mode in zip(ref_latents, modes)]
            sizes = [r[-1][0].shape[1] for r in records]   # the last block reads every reference
            refs = _cache[key] = _RefSet(_concat_kv(records), sizes)
            del records
            logger.info("KludgeAnimaSnapRef: encoded %d reference(s), %d tokens%s", len(sizes), sum(sizes),
                        f", style read from block {start}" if start else "")
        elif next(reversed(_cache)) != key:
            _cache[key] = _cache.pop(key)   # most recently used last
        kv, sizes = refs.load(x.device), refs.sizes

        flags = options.get("cond_or_uncond") or [0]
        positive = [f == 0 for f in flags]
        rows = x.shape[0] // len(flags)
        fade = uncond_bias is not None and not all(positive)   # negative rows read the reference, weaker
        if in_uncond or fade or all(positive):
            split, ref_last = 0, True
        elif not any(positive):
            return executor(x, timesteps, context, fps, padding_mask, **kwargs)
        elif positive == sorted(positive):                 # [negative ..., positive ...]
            split, ref_last = rows * positive.index(True), True
        elif positive == sorted(positive, reverse=True):   # [positive ..., negative ...]
            split, ref_last = rows * positive.index(False), False
        else:
            raise RuntimeError(f"SnapRef (kludge): unsupported cond/uncond layout {flags}")
        bias = None
        if fade or any(b != 0.0 for b in biases):
            bias = torch.cat([torch.full((n,), b, device=x.device, dtype=torch.float32) for n, b in zip(sizes, biases)])
            bias = bias.view(1, 1, 1, -1)
            if fade:
                extra = torch.tensor([0.0 if p else uncond_bias for p in positive for _ in range(rows)],
                                     device=x.device, dtype=torch.float32)
                bias = bias + extra.view(-1, 1, 1, 1)
        attns = [getattr(b, "_orig_mod", b).self_attn for b in dm.blocks]
        # first row of each kind, for a node that runs attention on groups of rows (see _compute_attention)
        rowsel = (rows * positive.index(True) if True in positive else 0,
                  rows * positive.index(False) if False in positive else 0)
        start = _style_start(modes, len(attns))
        lead = sum(n for n, m in zip(sizes, modes) if m != "style")   # tokens of the references read everywhere
        groups = (None, None)
        region = options.get(REGION_KEY)
        if region is not None:
            # token grid as the model builds it: pad_to_patch_size pads an odd latent, so round up
            p = dm.patch_spatial
            lh, lw = x.shape[-2] / p, x.shape[-1] / p
            th, tw = math.ceil(lh), math.ceil(lw)
            rkey = (region["key"], tuple(x.shape[-2:]), tuple(sizes), x.device)
            if rkey not in region_cache:
                region_cache.clear()
                region_cache[rkey] = _region_groups(region, slots, sizes, modes, lh, lw, th, tw, x.device)
            groups = region_cache[rkey]
        for i, (attn, (k_r, v_r)) in enumerate(zip(attns, kv)):
            if i < start:   # before the style start: only the leading (non-style) references are kept
                attn._ksr_k, attn._ksr_v = k_r, v_r
                attn._ksr_bias = None if bias is None else bias[..., :lead]
                attn._ksr_region = groups[1]
            else:
                attn._ksr_k, attn._ksr_v, attn._ksr_bias = k_r, v_r, bias
                attn._ksr_region = groups[0]
            attn._ksr_split, attn._ksr_ref_last, attn._ksr_state = split, ref_last, "read"
            attn._ksr_rows, attn._ksr_rowsel = x.shape[0], rowsel
        swapped = []
        try:
            if tgt is not None:   # after the reference pass: the reference stream never runs the target branch
                for attn, per in zip(attns, _tgt_modules(ad, tgt, attns, dm, x)):
                    for name, mod in per.items():
                        mod.split, mod.ref_last = split, ref_last
                        setattr(attn, name, mod)
                        swapped.append((attn, name, mod.inner))
            return executor(x, timesteps, context, fps, padding_mask, **kwargs)
        finally:
            for attn, name, inner in swapped:
                setattr(attn, name, inner)
            for attn in attns:
                attn._ksr_state = None
                attn._ksr_k = attn._ksr_v = attn._ksr_bias = attn._ksr_region = None
    return wrapper


def _outer_sample_wrapper(executor, *args, **kwargs):
    try:
        return executor(*args, **kwargs)
    finally:   # end of a sampling run, also after an error or an interrupt
        for refs in _cache.values():
            refs.park()


def _on_detach(patcher, unpatch_all=True):
    # unpatch_all False = the loaded model is only handed to another clone (every sampling run); True = unloaded
    if unpatch_all:
        _cache.clear()
        _row_loras.clear()


def _run_outside(m):
    """Move this node's DIFFUSION_MODEL wrapper in front of the _RUN_INSIDE ones applied earlier in the chain (the
    first wrapper runs outermost), so the chain order of the two nodes does not matter. Others keep their order."""
    wrappers = m.wrappers[comfy.patcher_extension.WrappersMP.DIFFUSION_MODEL]   # this clone's own dict
    keys = list(wrappers)
    first = min((keys.index(k) for k in _RUN_INSIDE if k in keys), default=None)
    if first is None or first > keys.index(KEY):
        return
    keys.remove(KEY)
    keys.insert(first, KEY)
    ordered = {k: wrappers[k] for k in keys}
    wrappers.clear()
    wrappers.update(ordered)


def _adapter_files():
    names = folder_paths.get_filename_list("loras")
    return [n for n in names if "snapref" in n.lower() or "anima_ref_kv" in n] or names


# mode labels shown in the node (the SnapRef node's own names) -> the keys in the weight file. Workflows saved
# before the rename hold the keys (cs / char / style); they stay valid (VALIDATE_INPUTS, web/snapref_modes.js).
MODES = {"Character & Style": "cs", "Character": "char", "Style": "style"}
_MODE_KEYS = {**MODES, **{k: k for k in MODES.values()}, "same": "same"}
_MODE_INPUTS = ("mode", "mode_2", "mode_3", "mode_4", "mode_5", "mode_6")
# two_characters: the mode a character picture is read in (the SnapRef node's DUO_OF); a Style picture stays Style
_DUO_OF = {"cs": "duo", "char": "char_duo"}
_DUO_MAX = 2   # one picture per character; the branch was trained on two characters


class KludgeAnimaSnapRef:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "model": ("MODEL",),
            "clip": ("CLIP", {"tooltip": "Encodes ref_caption for the reference."}),
            "vae": ("VAE",),
            "image": ("IMAGE", {"tooltip": "The reference picture (first image of a batch)."}),
            "adapter": (_adapter_files(), {"tooltip": "SnapRef weights in models/loras."}),
            "mode": (list(MODES), {"tooltip": "Character & Style: character and art style from the reference. "
                                              "Character: character only; style from the model and the prompt. "
                                              "Style: only the art style of the picture; write the character and "
                                              "the scene in the prompt (needs weights with a style branch, such as "
                                              "snapref_v2s_pre1)."}),
            "strength": ("FLOAT", {"default": 0.0, "min": -3.0, "max": 3.0, "step": 0.1,
                                   "tooltip": "Attention to the reference, log scale. 0 = as trained, +1 = about 2.7x "
                                              "more, -1 = about 2.7x less (the outfit follows the prompt more)."}),
            "fidelity": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 1.0, "step": 0.05,
                                   "tooltip": "1 = keep every detail of the reference. Lower: the negative branch reads "
                                              "the reference too, so the prompt is followed more freely. "
                                              "Ignored when ref_in_uncond is on."}),
        }, "optional": {
            # Widget order: the first picture's weight under the main settings, then settings for every picture,
            # then weight and mode of each further picture. Workflows
            # saved before 0.1.10 hold older orders; web/snapref_modes.js (LAYOUTS) puts their values back by
            # name. A new widget goes into that file's NEW layout too.
            "image_2": ("IMAGE", {"tooltip": "Another picture of the same character (for example a full-body view)."}),
            "image_3": ("IMAGE", {"tooltip": "A third picture of the same character."}),
            **{f"image_{i}": ("IMAGE", {"tooltip": "A further reference picture (six in all). Each picture of one "
                                                   "megapixel takes about 0.9 GB of GPU memory and a little time."})
               for i in (4, 5, 6)},
            "weight_1": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 2.0, "step": 0.05,
                                   "tooltip": "How much image counts next to the other references. 0 = left out. "
                                              "Only with multi_layout separate."}),
            "ref_in_uncond": ("BOOLEAN", {"default": False, "tooltip": "The negative branch reads the reference fully "
                                          "(same as fidelity 0): weaker reference, closer to the prompt."}),
            "multi_layout": (["separate", "stitch"], {"tooltip": "separate: every reference encoded on its own. stitch: "
                                                      "side by side in one reference (also for two characters)."}),
            "ref_megapixels": ("FLOAT", {"default": 1.0, "min": 0.25, "max": 2.0, "step": 0.05,
                                         "tooltip": "Each reference is shrunk (never enlarged) to this area. "
                                                    "Trained at 1.0 or less; smaller is a little faster."}),
            "ref_caption": ("STRING", {"multiline": True, "default": "",
                                       "tooltip": "Optional appearance tags of the reference. Empty works."}),
            "weight_2": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 2.0, "step": 0.05, "tooltip": "How much image_2 counts."}),
            "mode_2": (["same", *MODES], {"tooltip": "Experimental: read image_2 in another mode than image, for "
                                          "example a character picture in Character and a style picture in Style. "
                                          "The weights were not trained for mixed modes. Mixed with another "
                                          "mode, Style pictures are read from block 10 of 28 on, as in the "
                                          "SnapRef node's Mix. Ignored with multi_layout stitch."}),
            "weight_3": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 2.0, "step": 0.05, "tooltip": "How much image_3 counts."}),
            "mode_3": (["same", *MODES], {"tooltip": "Experimental: the mode of image_3."}),
            **{k: v for i in (4, 5, 6) for k, v in (
                (f"weight_{i}", ("FLOAT", {"default": 1.0, "min": 0.0, "max": 2.0, "step": 0.05,
                                           "tooltip": f"How much image_{i} counts."})),
                (f"mode_{i}", (["same", *MODES], {"tooltip": f"Experimental: the mode of image_{i}."})))},
            # last on purpose: widget values are saved by position (web/snapref_modes.js)
            "two_characters": ("BOOLEAN", {"default": False,
                                           "tooltip": "On: every character picture is a DIFFERENT character, two at "
                                                      "most, and they are kept apart without boxes (off: every "
                                                      "picture is the same character). Write a people tag such as "
                                                      "2girls and the scene. With one picture, the prompt describes "
                                                      "the other character. Needs weights with a two-character "
                                                      "branch (snapref_v3 or later). Style pictures are not counted."}),
        }}

    @classmethod
    def VALIDATE_INPUTS(cls, mode="Character & Style", mode_2="same", mode_3="same", mode_4="same", mode_5="same",
                        mode_6="same"):
        # replaces ComfyUI's list check for these inputs, so that the old values cs / char / style still pass
        for name, value in zip(_MODE_INPUTS, (mode, mode_2, mode_3, mode_4, mode_5, mode_6)):
            if value not in _MODE_KEYS or (name == "mode" and value == "same"):
                return f"{name}: '{value}' is not one of {', '.join((['same'] if name != 'mode' else []) + list(MODES))}"
        return True

    RETURN_TYPES = ("MODEL",)
    FUNCTION = "apply"
    CATEGORY = "kludge"
    DESCRIPTION = ("SnapRef character reference for Anima, with a runtime that stays fast on int8 models and "
                   "works with Anima Block Compile. Needs SnapRef weights in models/loras. Write only the scene "
                   "in the prompt.")

    def apply(self, model, clip, vae, image, adapter, mode, strength, fidelity, image_2=None, image_3=None,
              weight_1=1.0, weight_2=1.0, weight_3=1.0, multi_layout="separate", ref_megapixels=1.0, ref_caption="",
              ref_in_uncond=False, mode_2="same", mode_3="same", image_4=None, image_5=None, image_6=None,
              weight_4=1.0, weight_5=1.0, weight_6=1.0, mode_4="same", mode_5="same", mode_6="same",
              two_characters=False):
        mode, mode_2, mode_3, mode_4, mode_5, mode_6 = (_MODE_KEYS[m] for m in (mode, mode_2, mode_3, mode_4, mode_5, mode_6))
        path = folder_paths.get_full_path_or_raise("loras", adapter)
        if path not in _adapters:
            _adapters[path] = _Adapter(path)
        ad = _adapters[path]
        block_map = _block_map(ad.block_indices, model.get_model_object("diffusion_model"))
        # (picture, weight, mode, input slot: 1 = image, 2 = image_2, ... for Anima SnapRef Region)
        refs = [(px[:1], float(w), mode if m == "same" else m, slot)
                for slot, (px, w, m) in enumerate(
                    ((image, weight_1, mode), (image_2, weight_2, mode_2), (image_3, weight_3, mode_3),
                     (image_4, weight_4, mode_4), (image_5, weight_5, mode_5), (image_6, weight_6, mode_6)), 1)
                if px is not None and w > 0]
        if not refs:
            raise ValueError("SnapRef (kludge): every reference has weight 0")
        if two_characters:
            refs = [(px, w, _DUO_OF.get(m, m), slot) for px, w, m, slot in refs]
            count = sum(m in _DUO_OF.values() for _, _, m, _ in refs)
            if count > _DUO_MAX:
                raise ValueError(f"SnapRef (kludge): with two_characters on, give one picture per character, "
                                 f"{_DUO_MAX} at most ({count} given). Several pictures of one character work only "
                                 "with it off.")
            if count and len(refs) > 1 and multi_layout == "stitch":
                raise ValueError("SnapRef (kludge): two_characters reads one picture per character; set multi_layout "
                                 "to separate")
        slots = True
        if len(refs) > 1 and multi_layout == "stitch":
            refs = [(_stitch([r[0] for r in refs]), 1.0, mode, 0)]
            slots = None
        # style references last (keys are order-free), so the blocks that skip them read a prefix (_make_wrapper)
        refs = sorted(refs, key=lambda r: r[2] == "style")
        slots = slots and [r[3] for r in refs]
        refs = [r[:3] for r in refs]
        modes = [m for _, _, m in refs]
        # style needs a style branch: say so before any encoding,
        # and the two-character modes their branches. One reference-pass LoRA per mode in use; target-stream
        # branches (two characters) go to the rows that read the reference
        patches, ref_loras, tgt_branches = {}, {}, {}
        for m in dict.fromkeys(modes):
            ref_branches, tgt = ad.branches_for(m, adapter)
            patches, ref_loras[m] = _lora_sets(ad, block_map, ref_branches)
            tgt_branches.update({id(b): b for b in tgt})
        tgt = _tgt_sets(list(tgt_branches.values()), block_map, adapter)
        latents, sizes = zip(*(_encode_image(model, vae, px, ref_megapixels) for px, _, _ in refs))
        biases = [float(strength) + math.log(w) for _, w, _ in refs]
        uncond_bias = None if fidelity >= 1.0 or ref_in_uncond else math.log(max(1.0 - float(fidelity), 1e-6))
        cond = clip.encode_from_tokens_scheduled(clip.tokenize(ref_caption.strip()))[0]

        _patch_attention()
        m = model.clone()
        loaded = m.add_patches(patches, 1.0)
        if len(loaded) != len(patches):
            raise RuntimeError(f"SnapRef (kludge): only {len(loaded)} of {len(patches)} target LoRA weights fit this model")
        m.add_wrapper_with_key(comfy.patcher_extension.WrappersMP.APPLY_MODEL, KEY, _apply_model_wrapper)
        m.add_wrapper_with_key(comfy.patcher_extension.WrappersMP.DIFFUSION_MODEL, KEY,
                               _make_wrapper(ad, ref_loras, list(latents), cond, modes, biases, ref_in_uncond, uncond_bias,
                                             slots, tgt))
        _run_outside(m)
        m.add_wrapper_with_key(comfy.patcher_extension.WrappersMP.OUTER_SAMPLE, KEY, _outer_sample_wrapper)
        m.add_callback_with_key(comfy.patcher_extension.CallbacksMP.ON_DETACH, KEY, _on_detach)
        logger.info("KludgeAnimaSnapRef: %s, reference %s, mode %s, strength %g, fidelity %g%s", adapter,
                    ", ".join(f"{w}x{h} w{wt:g}" for (w, h), (_, wt, _) in zip(sizes, refs)), "+".join(modes), strength, fidelity,
                    ", in uncond" if ref_in_uncond else "")
        return (m,)


# ---------------------------------------------------------------------------------------------------
# per-box reading

def _box_list(bboxes):
    """Create Bounding Boxes' bboxes output ([[{x, y, width, height}, ...]] in canvas pixels) -> list of boxes."""
    if isinstance(bboxes, dict):
        return [bboxes]
    if isinstance(bboxes, list) and bboxes and isinstance(bboxes[0], list):
        return bboxes[0]
    return list(bboxes or [])


class KludgeAnimaSnapRefRegion:
    """Tells Anima SnapRef (kludge) where each picture goes. Only sets a transformer option: the SnapRef wrapper
    knows the encoded references and builds the token groups (_region_groups)."""

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "model": ("MODEL", {"tooltip": "A model with Anima SnapRef (kludge) on it (before or after this node)."}),
            # forceInput: the frontend draws BOUNDING_BOX as a one-box x/y/width/height editor otherwise
            "bboxes": ("BOUNDING_BOX", {"forceInput": True, "tooltip": "bboxes output of Bounding Box Editor or "
                                                                        "Create Bounding Boxes."}),
            "width": ("INT", {"default": 1024, "min": 16, "max": 16384, "step": 16,
                              "tooltip": "The width set on the box node (the image width)."}),
            "height": ("INT", {"default": 1024, "min": 16, "max": 16384, "step": 16,
                               "tooltip": "The height set on the box node (the image height)."}),
            **{f"box_{n}": ("INT", {"default": 0, "min": 0, "max": 64,
                                    "tooltip": ("Box of the SnapRef node's image input" if n == 1 else
                                                f"Box of the SnapRef node's image_{n}") +
                                               ", as numbered in the box preview. 0 (default) = the whole image, "
                                               "as without this node (e.g. for a Style picture). Pictures not "
                                               "connected there are ignored."})
               for n in range(1, 7)},
            "grow": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 16.0, "step": 0.5,
                               "tooltip": "Widen every box by this many tokens (16 px each). Keep 0 when boxes "
                                          "touch: a wider box lets the neighbour's accessories leak in."}),
        }}

    RETURN_TYPES = ("MODEL",)
    FUNCTION = "apply"
    CATEGORY = "kludge"
    DESCRIPTION = ("One box per reference picture of Anima SnapRef (kludge): each picture is read only by the image "
                   "inside its box, so two characters no longer blend. Every picture starts at 0 (the whole image, "
                   "as without this node): set box_n for the pictures that go in a box. Outside every box the image "
                   "reads only the pictures left at 0.")

    def apply(self, model, bboxes, width, height, box_1, box_2, box_3, box_4, box_5, box_6, grow):
        boxes = [{k: float(b[k]) for k in ("x", "y", "width", "height")} for b in _box_list(bboxes)]
        if not boxes:
            raise RuntimeError("Anima SnapRef Region: no boxes in bboxes")
        assign = (box_1, box_2, box_3, box_4, box_5, box_6)
        region = {"boxes": boxes, "assign": assign, "canvas": (int(width), int(height)), "grow": float(grow)}
        region["key"] = repr(sorted(region.items()))
        m = model.clone()
        options = dict(m.model_options.get("transformer_options", {}))
        options[REGION_KEY] = region
        m.model_options["transformer_options"] = options
        logger.info("Anima SnapRef Region: %d boxes on %dx%d, pictures -> boxes %s, grow %g", len(boxes), width,
                    height, list(assign), grow)
        return (m,)
