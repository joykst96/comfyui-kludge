"""NegPip for Anima: negative prompt weights such as (tag:-1) that remove a concept from the positive prompt.

Written from scratch for comfyui-kludge from the published idea only (NegPiP by hako-mikan; the first ComfyUI
version is by laksjdjf). No code from those or any other NegPip implementation was read or copied. MIT.

Why a node is needed. ComfyUI's Anima path (comfy/ldm/anima/model.py, Anima.preprocess_text_embeds) multiplies
the LLM adapter output by the T5 token weight. That context feeds both the key and the value of every DiT
cross-attention, so a weight of -1 flips the key as well: the image tokens stop attending to the tag in the
intended way and the picture falls apart (washed-out colors, wrong hair and clothes, smudges).

What this node does. The key should see the tag as usual (weight |w|), the value should push away from it
(weight w). So for a prompt that has a negative weight:
  1. preprocess_text_embeds returns two contexts side by side on the feature axis,
     [adapter * |w|, adapter * w], each padded the way core pads one (zeros up to 512 tokens).
  2. an attn2_patch in each DiT cross-attention (comfy/ldm/cosmos/predict2.py, Attention.compute_qkv) splits
     that context: the first half goes to k_proj, the second half to v_proj.
For a prompt without negative weights the core function runs unchanged and the patch does nothing, so the
output is bit-identical to the model without this node.

How it is hooked. preprocess_text_embeds is wrapped once on the Anima class; the wrapper falls through to the core
function unless the instance has `kludge_negpip` set, which the node sets with an object patch. It can't be an
object patch holding a bound method: Anima Block Compile clones the model with disable_dynamic=True, which builds
a new model object and copies the object patches, so a captured method would run the old model's adapter
(without the LoRA weights merged into the new one).

The sign lives in the conditioning tensor itself (its last dim is 2x the context dim), not in transformer_options
or any other per-run state. Block Compile filters out transformer_options guards, so state passed there could be
silently ignored by a compiled block; a tensor shape is guarded, so a compiled block always matches the context.
"""

import logging

import torch

import comfy.ldm.anima.model as anima_model

logger = logging.getLogger(__name__)

FLAG = "kludge_negpip"


def _install_class_hook():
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
        return torch.cat((out * w.abs(), out * w), dim=-1)

    preprocess_text_embeds._kludge_negpip = True
    preprocess_text_embeds.__wrapped__ = core
    cls.preprocess_text_embeds = preprocess_text_embeds
    logger.info("KludgeAnimaNegPip: hooked Anima.preprocess_text_embeds")


def _make_attn2_patch(context_dim):
    def attn2_patch(q, k, v, pe=None, attn_mask=None, extra_options=None):
        if k.shape[-1] != 2 * context_dim:   # plain context (no negative weights): leave it alone
            return {}
        return {"k": k[..., :context_dim].contiguous(), "v": v[..., context_dim:].contiguous()}
    return attn2_patch


class KludgeAnimaNegPip:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"model": ("MODEL",)}}

    RETURN_TYPES = ("MODEL",)
    FUNCTION = "patch"
    CATEGORY = "kludge"
    DESCRIPTION = ("Negative prompt weights for Anima: (tag:-1) in the positive prompt removes the tag instead of "
                   "breaking the image. Works at CFG 1 (Turbo), where the negative prompt is ignored. "
                   "Place before Anima Block Compile.")

    def patch(self, model):
        dm = model.get_model_object("diffusion_model")
        if not isinstance(dm, anima_model.Anima):
            raise ValueError("Anima NegPip: this model is not Anima")
        _install_class_hook()
        context_dim = dm.blocks[0].cross_attn.context_dim

        m = model.clone()
        m.add_object_patch(f"diffusion_model.{FLAG}", True)
        m.set_model_attn2_patch(_make_attn2_patch(context_dim))
        return (m,)
