"""NegPip for Anima: a negative prompt that works at CFG 1, and negative prompt weights such as (tag:-1).

Written from scratch for comfyui-kludge from the published idea only (NegPiP by hako-mikan; the first ComfyUI
version is by laksjdjf). No code from those or any other NegPip implementation was read or copied. MIT.

Why the model needs a patch. ComfyUI's Anima path (comfy/ldm/anima/model.py, Anima.preprocess_text_embeds)
multiplies the LLM adapter output by the T5 token weight. That context feeds both the key and the value of every
DiT cross-attention, so a weight of -1 flips the key as well: the image tokens stop attending to the tag in the
intended way and the picture falls apart (washed-out colors, wrong hair and clothes, smudges).

Model side. The key should see the tag as usual (weight |w|), the value should push away from it (weight w).
So for a prompt that has a negative weight:
  1. preprocess_text_embeds returns both contexts stacked on a new axis, (B, N, 2, D) =
     [adapter * |w|, adapter * w], each padded the way core pads one (zeros up to 512 tokens).
  2. an attn2_patch in each DiT cross-attention (comfy/ldm/cosmos/predict2.py, Attention.compute_qkv) splits
     that context: [:, :, 0] goes to k_proj, [:, :, 1] to v_proj.
For a prompt without negative weights the core function runs unchanged and the patch does nothing.

Conditioning side. The negative prompt's Qwen3 states and T5 tokens are appended to the positive's, with the T5
weights times -strength, and the adapter runs once over both (the same as writing the negative as (tag:-w) at the
end of the positive). The negative's </s> token is left out: flipped, it washes the whole picture out.

How it is hooked. preprocess_text_embeds is wrapped once on the Anima class; the wrapper falls through to core
unless the model instance has `kludge_negpip` set, which the node sets with an object patch. It can't be an object
patch holding a bound method: Anima Block Compile clones the model with disable_dynamic=True, which builds a new
model object and copies the object patches, so a captured method would run another model's adapter.

The sign lives in the conditioning tensor itself (a 4-D context instead of 3-D), not in transformer_options or any
other per-run state. Block Compile filters out transformer_options guards, so state passed there could be silently
ignored by a compiled block. It has to be the rank, not a size: the first version doubled the feature dim, and once
dynamo had seen both widths it made that dim dynamic; a block traced for a model without this node (no split, and
the int8 linear is an opaque op that pins nothing) then accepted the doubled context and ran it unsplit. Tensor
rank is always static in dynamo's guards, so a graph traced on a 3-D context never runs a 4-D one.
"""

import logging

import torch

import comfy.ldm.anima.model as anima_model
import nodes

logger = logging.getLogger(__name__)

FLAG = "kludge_negpip"


def _install_hook():
    cls = anima_model.Anima
    if getattr(cls.preprocess_text_embeds, "_kludge_negpip", False):
        return
    core = cls.preprocess_text_embeds

    def preprocess_text_embeds(self, text_embeds, text_ids, t5xxl_weights=None):
        if not getattr(self, FLAG, False) or text_ids is None or t5xxl_weights is None \
                or not bool((t5xxl_weights < 0).any()):
            return core(self, text_embeds, text_ids, t5xxl_weights=t5xxl_weights)
        out = core(self, text_embeds, text_ids, t5xxl_weights=None)  # unweighted adapter output, padded by core
        w = t5xxl_weights.to(out.dtype)
        if w.shape[1] < out.shape[1]:   # padded tokens are zero in out, so the pad weight does not matter
            w = torch.nn.functional.pad(w, (0, 0, 0, out.shape[1] - w.shape[1]))
        return torch.stack((out * w.abs(), out * w), dim=2)

    preprocess_text_embeds._kludge_negpip = True
    preprocess_text_embeds.__wrapped__ = core
    cls.preprocess_text_embeds = preprocess_text_embeds
    logger.info("KludgeAnimaNegPip: hooked Anima.preprocess_text_embeds")


def _attn2_patch(q, k, v, pe=None, attn_mask=None, extra_options=None):
    if k.ndim != 4:   # plain (B, N, D) context, no negative weights: leave it alone
        return {}
    return {"k": k[:, :, 0].contiguous(), "v": v[:, :, 1].contiguous()}


def _join(pos, neg, strength):
    """One positive cond entry + the negative entry -> joined entry (new list and dict, inputs untouched)."""
    pt, pd = pos
    nt, nd = neg
    if "t5xxl_ids" not in pd:
        raise ValueError("Anima NegPip: the positive does not come from an Anima text encoder (no t5xxl_ids)")
    nids = nd["t5xxl_ids"]
    nw = nd.get("t5xxl_weights", torch.ones(nids.shape[0]))
    keep = nids > 1   # T5: 0 pad, 1 </s>. A flipped </s> washes the whole picture out (soft, painterly, faded).
    nids, nw = nids[keep], nw[keep]
    pw = pd.get("t5xxl_weights", torch.ones(pd["t5xxl_ids"].shape[0]))
    d = pd.copy()
    d["t5xxl_ids"] = torch.cat((pd["t5xxl_ids"], nids))
    d["t5xxl_weights"] = torch.cat((pw, nw.to(pw.dtype) * -strength))
    pm, nm = pd.get("attention_mask"), nd.get("attention_mask")
    if pm is not None or nm is not None:   # not read by Anima today; kept consistent with the joined states
        pm = pm if pm is not None else torch.ones(pt.shape[:2], dtype=torch.long)
        nm = nm if nm is not None else torch.ones(nt.shape[:2], dtype=torch.long)
        d["attention_mask"] = torch.cat((pm.to(nm.dtype), nm), dim=-1)
    return [torch.cat((pt, nt.to(pt)), dim=1), d]


class KludgeAnimaNegPip:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "model": ("MODEL",),
            "positive": ("CONDITIONING",),
            "negative": ("CONDITIONING",),
            "enabled": ("BOOLEAN", {"default": True,
                                    "tooltip": "Off: model, positive and negative pass through untouched."}),
            "strength": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 10.0, "step": 0.05,
                                   "tooltip": "The negative prompt is appended to the positive with its weights "
                                              "times -strength. 0 is not the same as off."}),
            "negative_out": (["keep", "zero_out"], {
                "tooltip": "What goes on to the sampler's negative: the negative prompt as is, or zeroed out "
                           "(it is already in the positive). Only matters at CFG above 1."}),
        }}

    RETURN_TYPES = ("MODEL", "CONDITIONING", "CONDITIONING")
    RETURN_NAMES = ("model", "positive", "negative")
    FUNCTION = "patch"
    CATEGORY = "kludge"
    DESCRIPTION = ("Negative prompt for Anima at CFG 1 (Turbo): the negative is appended to the positive with "
                   "negative weights, and (tag:-1) written in the positive works too, instead of breaking the "
                   "image. Place after Anima Block Compile, right before the sampler.")

    def patch(self, model, positive, negative, enabled, strength, negative_out):
        if not enabled:
            return (model, positive, negative)
        dm = model.get_model_object("diffusion_model")
        if not isinstance(dm, anima_model.Anima):
            raise ValueError("Anima NegPip: this model is not Anima")
        _install_hook()

        m = model.clone()
        m.add_object_patch(f"diffusion_model.{FLAG}", True)
        m.set_model_attn2_patch(_attn2_patch)

        if len(negative) > 1:
            logger.warning("Anima NegPip: negative has %d entries; only the first is appended to the positive",
                           len(negative))
        if negative and "t5xxl_ids" in negative[0][1] and bool((negative[0][1]["t5xxl_ids"] > 1).any()):
            positive = [_join(p, negative[0], strength) for p in positive]
        if negative_out == "zero_out":
            negative = nodes.ConditioningZeroOut().zero_out(negative)[0]
        return (m, positive, negative)
