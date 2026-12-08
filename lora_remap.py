"""Anima 2.9B LoRA remap (and LLLite remap).

Anima 2.9B is the 28-block Anima (2B) with 12 blocks inserted at these new indices. The other 28
positions hold the original blocks in order, so a 2B LoRA fits once its block indices are moved:
2B block i -> LEGACY_BLOCK_MAP[i]. Same table as the community *_29b LoRA conversions.

The node sits after any LoRA loader (LoRA Manager, core LoraLoader, ...) and moves the patches that
came from 2B LoRAs. Patches of one LoRA file share a single `loaded_keys` set (comfy.lora.load_lora),
so each LoRA is judged on its own: one that only touches blocks < 28 is treated as a 2B LoRA, one that
reaches block 28+ is already a 2.9B LoRA and is left alone.

Core Anima LLLite (comfy/ldm/anima/lllite.py) looks its modules up by the running block's index, so a 2B
LLLite on 2.9B lands on the wrong blocks. The node also adds a diffusion-model wrapper that, while sampling,
hands each 2B LLLite patch the 2B index of the block (inserted blocks get nothing). It works at run time, so
Apply Anima LLLite can come before or after this node.
"""

import logging
import re
import uuid

import comfy.patcher_extension

logger = logging.getLogger(__name__)

INSERTED_BLOCKS = (2, 5, 8, 11, 14, 17, 21, 24, 27, 30, 33, 36)
LEGACY_BLOCK_MAP = tuple(i for i in range(40) if i not in INSERTED_BLOCKS)
TO_2B_BLOCK = {block: i for i, block in enumerate(LEGACY_BLOCK_MAP)}
BLOCK_KEY = re.compile(r"^(diffusion_model\.blocks\.)(\d+)(\..+)$")

LLLITE_MODULE = "comfy.ldm.anima.lllite"
LLLITE_ATTENTION = "AnimaLLLiteAttentionPatch"   # attn1_patch / attn2_patch: patch(q, k, v, pe=, attn_mask=, extra_options=)
LLLITE_MLP = "AnimaLLLiteMLPPatch"              # mlp_patch: patch({"x", "transformer_options"}) -> args
LLLITE_WRAPPER_KEY = "kludge_anima29b_lllite_remap"


def _is_anima_29b(model):
    config = getattr(model.model.model_config, "unet_config", {})
    return config.get("image_model") == "anima" and config.get("num_blocks") == 40


def _lora_id(patch):
    # (strength_patch, adapter, strength_model, offset, function); raw tensor patches have no loaded_keys
    return id(getattr(patch[1], "loaded_keys", None))


class _LLLite2BOn29B:
    """A core LLLite patch made for 2B, called with the 2B block index (inserted 2.9B blocks are skipped)."""

    def __init__(self, inner):
        self.inner = inner
        self.mlp = type(inner).__name__ == LLLITE_MLP

    def __getattr__(self, name):   # .patch, .to(), .models() ... of the core patch
        if name == "inner" or name.startswith("__"):   # copy / pickle probe before __init__ ran
            raise AttributeError(name)
        return getattr(self.inner, name)

    def __call__(self, *args, **kwargs):
        if self.mlp:
            options = args[0]["transformer_options"]
        else:
            options = kwargs["extra_options"]
        block = options["block_index"]
        old = TO_2B_BLOCK.get(block)
        if old is None:   # an inserted block: no LLLite module belongs here
            if self.mlp:
                return args[0]
            q, k, v = args[:3]
            return {"q": q, "k": k, "v": v, "pe": kwargs.get("pe"), "attn_mask": kwargs.get("attn_mask")}
        options["block_index"] = old
        try:
            return self.inner(*args, **kwargs)
        finally:
            options["block_index"] = block


CACHE_ATTR = "_kludge_29b_remap"   # the wrapper kept on the core patch, so every sampling step gets the same object


def _wrap(patch):
    if type(patch).__module__ != LLLITE_MODULE or type(patch).__name__ not in (LLLITE_ATTENTION, LLLITE_MLP):
        return patch
    lllite = getattr(getattr(getattr(patch, "patch", None), "model_patch", None), "model", None)
    if getattr(lllite, "block_count", 99) > 28:   # made for 2.9B (or unreadable): leave it alone
        return patch
    wrapped = getattr(patch, CACHE_ATTR, None)
    if wrapped is None:
        wrapped = _LLLite2BOn29B(patch)
        setattr(patch, CACHE_ATTR, wrapped)
    return wrapped


def _lllite_remap_wrapper(executor, *args, **kwargs):
    options = kwargs.get("transformer_options")
    patches = options.get("patches") if options else None
    if patches:
        new = None
        for name, plist in patches.items():
            if not isinstance(plist, list):
                continue
            out = [_wrap(p) for p in plist]
            if any(a is not b for a, b in zip(out, plist)):
                if new is None:
                    new = dict(patches)
                new[name] = out
        if new is not None:   # a copy: the model's own patch lists stay as Apply Anima LLLite left them
            options = dict(options)
            options["patches"] = new
            kwargs["transformer_options"] = options
    return executor(*args, **kwargs)


class KludgeAnima29BLoraRemap:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"model": ("MODEL",)}}

    RETURN_TYPES = ("MODEL",)
    FUNCTION = "remap"
    CATEGORY = "kludge"
    DESCRIPTION = ("Moves patches of 2B (28-block) Anima LoRAs onto the matching blocks of an Anima 2.9B model, and "
                   "makes 2B Anima LLLite (Apply Anima LLLite, before or after this node) use the matching blocks. "
                   "Place after the LoRA loaders. LoRAs already made for 2.9B are left as they are.")

    def remap(self, model):
        if not _is_anima_29b(model):
            return (model,)

        m = model.clone()
        wrapper_type = comfy.patcher_extension.WrappersMP.DIFFUSION_MODEL
        if not m.get_wrappers(wrapper_type, LLLITE_WRAPPER_KEY):
            m.add_wrapper_with_key(wrapper_type, LLLITE_WRAPPER_KEY, _lllite_remap_wrapper)

        max_block = {}
        for key, patches in model.patches.items():
            match = BLOCK_KEY.match(key)
            if match is None:
                continue
            for p in patches:
                lora = _lora_id(p)
                max_block[lora] = max(max_block.get(lora, -1), int(match.group(2)))
        legacy = {lora for lora, top in max_block.items() if top < 28}
        if not legacy:
            return (m,)

        patches_out = {}
        moved = 0
        for key, patches in model.patches.items():
            match = BLOCK_KEY.match(key)
            for p in patches:
                target = key
                if match is not None and _lora_id(p) in legacy:
                    target = f"{match.group(1)}{LEGACY_BLOCK_MAP[int(match.group(2))]}{match.group(3)}"
                    moved += 1
                patches_out.setdefault(target, []).append(p)
        m.patches = patches_out
        m.patches_uuid = uuid.uuid4()
        logger.info("KludgeAnima29BLoraRemap: moved %d patches from %d 2B LoRA(s) to 2.9B block positions", moved, len(legacy))
        return (m,)
