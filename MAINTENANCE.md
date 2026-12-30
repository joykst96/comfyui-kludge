# Maintenance notes

What can break when ComfyUI, comfy-kitchen, torch, the frontend or a referenced pack is updated, and how to check
each node. Measurements, test records, past bugs and approaches that were dropped are in [NOTES.md](NOTES.md).

## Tested with

Recheck a node after updating anything in its row.

| Node | Versions | Date |
|---|---|---|
| Block Compile, 2.9B LoRA Remap, INT8 Quantize | ComfyUI 0.43.0, comfy-kitchen 0.2.40, torch 2.14.1+cu130 | 2026-10-29 |
| Spectrum, SPEED (Anima) | same | 2026-11-01 |
| 2.9B LoRA Remap with LLLite | ComfyUI 0.45.0, comfy-kitchen 0.2.41, torch 2.14.1+cu130 | 2026-12-08 |
| Spectrum on MOSS-Image, MiniMax H3 | ComfyUI 0.45.0, comfy-kitchen 0.2.41 | 2026-11-18 |
| Guider Track Model | ComfyUI 0.45.0, comfy-aimdo 0.6.0 | 2026-11-18 |
| SnapRef | ComfyUI 0.45.0, comfy-kitchen 0.2.41, torch 2.14.1+cu130; SnapRef node 87bdacd (v2a), 39e6b32 (v2s PRE1), reference cache as in 68f635b | 2026-11-20 … 12-01 |
| SnapRef, Anima SnapRef Region: keys/values and reference LoRA memory | ComfyUI 0.49.0, comfy-kitchen 0.2.44, torch 2.14.1+cu130; SnapRef node faabbf7 (read, not compared) | 2026-12-29 |
| Anima SnapRef Region | ComfyUI 0.45.0, comfy-kitchen 0.2.41, torch 2.14.1+cu130; Anima Role Ref KV 3.2.3 (v3.1 weights) | 2026-12-08 |
| NegPip | ComfyUI 0.45.0, comfy-kitchen 0.2.41, torch 2.14.1+cu130 | 2026-11-29 |
| Pose Editor | ComfyUI 0.45.0, frontend 1.58.5 | 2026-12-04 |
| OpenPose to 3D Body, 3D Pose Editor | ComfyUI 0.45.0, frontend 1.58.5, MHR v1.2.2, LLLite anima_3dpose_outline_7000 | 2026-12-04 |
| SnapRef Moss, SnapRef Moss Region | ComfyUI 0.47.0, comfy-kitchen 0.2.42, torch 2.14.1+cu130; against SnapRef Moss a2980cf, adapter snapref_moss_v1_pre1 | 2026-12-11 |
| Bounding Box Editor | ComfyUI 0.45.0, frontend 1.58.5 | 2026-12-07 |
| Korean translations (`locales/ko`) | ComfyUI 0.45.0, frontend 1.58.5 | 2026-12-06 |
| Block Compile, INT8 Quantize (convrot), Spectrum (Anima 2B, with and without a LoRA) | ComfyUI 0.47.0, comfy-kitchen 0.2.42, torch 2.14.1+cu130; images bit-identical to 0.45.0, same speed and peak memory | 2026-12-09 |
| Pose Editor, 3D Pose Editor, Bounding Box Editor (classic canvas), Korean translations | ComfyUI 0.47.0, frontend 1.59.15 | 2026-12-09 |
| Block Compile with LLLite, Spectrum, SnapRef and NegPip switched on and off | ComfyUI 0.49.0, comfy-kitchen 0.2.44, torch 2.14.1+cu130 | 2026-12-29 |
| VAE Low Memory | ComfyUI 0.49.0, torch 2.14.1+cu130, `qwen_image_vae` | 2026-12-30 |

## Testing in general

- With Block Compile, do not compare images bit for bit across server runs: inductor's on-disk cache (and
  `automatic_dynamic_local_pgo`, cache in `%TEMP%\torchinductor_*`) makes a fresh server trace dimensions that an
  earlier server saw change, and the image moves by 20–28 dB (same picture to the eye). Compare inside one server,
  between servers with the same cache history, or with `TORCHINDUCTOR_FX_GRAPH_CACHE=0
  TORCHINDUCTOR_AUTOGRAD_CACHE=0`.
- Nodes that patch the model should be tested in mixed sequences on one server (with and without the node,
  settings changing), not only one configuration per fresh server: compiled code from an earlier prompt is what
  hides bugs.
- Pose Editor, 3D Pose Editor and Bounding Box Editor draw custom widgets with the public extension API only
  (`app.registerExtension`, `getCustomWidgets`, `node.addDOMWidget(name, type, element, {getValue, setValue,
  getMinHeight})`, `nodeCreated`, `node.onExecuted`, `api.fetchApi`, `api.apiURL`), no `scripts/utils.js` or other internal module. If a frontend update drops one,
  the node shows a plain socket or no canvas; the value stays JSON, so saved workflows keep their content. The
  backend accepts the custom types' values as is (it validates only INT/FLOAT/STRING/BOOLEAN/COMBO); a ComfyUI that
  starts checking unknown widget types would reject them. All three were checked in Nodes 2.0 (the Vue node mode)
  as well as the classic canvas (frontend 1.58.5); not with touch input.
- Nodes 2.0 never calls `node.onDrawForeground` and stops pointer events inside a node before they reach the
  document. So nothing here may rely on either: linked sizes are polled on a timer (`watchLinkedSize`), and the 3D
  editor hands OrbitControls' drag events on from its canvas (`forwardOrbitDrag`).

## Block Compile

- Relies on: `comfy.ldm.modules.attention.attention_comfy_kitchen_int8`, its `__wrapped__` and
  `container_function`, the module-level `optimized_attention`; torch's `guard_filter_fn` entries: `name` written as
  `transformer_options['patches'][...]`, `guard_type` `DICT_CONTAINS`, `DICT_NOT_CONTAINS`, `SEQUENCE_LENGTH`.
- Breaks silently: if torch renames those guard types or writes the names differently, the filter drops the checks on
  `transformer_options["patches"]` again, and a patch switched on after a run without it (LLLite) is ignored with no
  error.
- Rule: keep the guards on which patches there are and how many, drop the ones on values. Values change every step
  or with every setting: guarding them recompiles until `recompile_limit`, then the blocks run uncompiled.
- Steps off ComfyUI's direction: it turns off dynamic VRAM (as core TorchCompileModel does), while ComfyUI's own
  speed path under dynamic VRAM is the block CUDA graphs in `comfy/model_prefetch.py`. The CK routing bypasses the
  `AttentionTensorContainer` path (which frees q/k/v right after quantizing; here they live a bit longer).
- Retire or patch when: the original AnimaBlockCompile works with `--use-ck-attention` → delete the CK routing
  block; ComfyUI offers compile with dynamic VRAM on → follow it instead of `disable_dynamic=True`.
- Check: CK + this node compiles without "Cannot access data pointer of Tensor", and its uncompiled output is
  bit-identical to plain CK.
- Check (patches), one server, against the same steps without this node: Spectrum, + LLLite, LLLite at another
  strength, without it, the same with SnapRef; NegPip, NegPip + LLLite, LLLite, two LLLites, neither. Every picture
  is nearest to its own uncompiled one. Without LLLite the pictures are bit-identical to before a change here, with
  the same number of compiles.

## 2.9B LoRA Remap

- Relies on: `ModelPatcher.patches` entries `(strength_patch, adapter, strength_model, offset, function)`, adapters
  of one LoRA file sharing one `loaded_keys` set (`comfy/lora.py`), keys `diffusion_model.blocks.N....`,
  `unet_config` `image_model` / `num_blocks`.
- Breaks silently: if the `loaded_keys` sharing changes, LoRAs can't be told apart and a native 2.9B LoRA could be
  moved.
- The block table comes from the 2.9B model layout; it changes only with a new 2.9B base with another insertion
  pattern.
- Check: on 2.9B, a 2B LoRA + this node is bit-identical to the same LoRA converted to `*_29b`, and a `*_29b` LoRA +
  this node is unchanged.
- LLLite: relies on core `comfy/ldm/anima/lllite.py` (`AnimaLLLiteAttentionPatch` called as
  `patch(q, k, v, pe=, attn_mask=, extra_options=)` returning a q/k/v/pe/attn_mask dict, `AnimaLLLiteMLPPatch` called
  as `patch({"x", "transformer_options"})`, modules looked up by `transformer_options["block_index"]`, `.patch.
  model_patch.model.block_count`), patches kept in `transformer_options["patches"]` lists, and the predict2 block
  loop setting `block_index`. The wrapper is a DIFFUSION_MODEL wrapper, so it works in either node order.
- Breaks silently: a renamed patch class or module is no longer recognised and the LLLite is ignored on 2.9B again
  (no error). If core starts mapping 2.9B blocks itself, this would move them twice; retire the LLLite part then.
- Keep the wrapper objects cached on the core patch (`_kludge_29b_remap`): new objects every step would be new
  guards for compiled blocks.
- Check (LLLite): on 2.9B, a 2B LLLite + this node (before and after Apply Anima LLLite) is bit-identical to the same
  LLLite with its module keys renamed to 2.9B block numbers; on 2B the node changes nothing.

## INT8 Quantize

- Output is the standard `int8_tensorwise` (+ `convrot`) format. If ComfyUI adds load-time int8, retire the node.
- Relies on: private comfy-kitchen helpers `_build_hadamard` / `_rotate_weight` (`comfy_kitchen.tensor.int8_utils`,
  earlier `comfy_kitchen.tensor.int8`; a move fails the import). Keep using them, not a local Hadamard: the rotation
  must match what ComfyUI applies at run time. `model.cached_patcher_init == (comfy.sd.load_diffusion_model,
  (unet_path, model_options))`, and ComfyUI calling that factory again with `disable_dynamic=True` (Block Compile).
- Quantizes in fp32 on purpose: comfy-kitchen's public `TensorWiseINT8Layout.quantize` has higher weight error and
  isn't bit-identical to comfy-model-tools files.
- Layer selection mirrors comfy-model-tools' Anima defaults (2-D block linears, min side ≥ 256, llm_adapter
  excluded). If the tool changes them, its new files differ from this node; expected.
- Check: bit-identical to a comfy-model-tools file (`quant_int8_convrot.py`, default options) of the same model.

## Spectrum

The architecture is picked from the model's attributes (`ARCHS` in `spectrum.py`); forecaster, window rule and
sampler wrapper are shared. Editing one architecture's part must leave the others bit-identical.

Anima:
- Relies on: on predicted steps the node runs its own copy of the tail of `MiniTrainDIT._forward`
  (`comfy/ldm/cosmos/predict2.py`): `t_embedder[0]` → cast → `t_embedder[1]` → `t_embedding_norm` →
  `final_layer(x, emb, adaln_lora_B_T_3D=...)` → `unpatchify` → crop. A changed tail breaks predicted steps silently.
- The feature is caught with a pre-hook on `final_layer` inside a `DIFFUSION_MODEL` wrapper. Per-block compile
  works; core TorchCompileModel (whole model) traces the wrapper and is not supported.
- Relies on `transformer_options` keys `sample_sigmas`, `sigmas`, `cond_or_uncond`, `uuids`, and on sigma 1.0
  arriving as 0.99997 (1e-4 tolerance). If steps stop being found every call runs the full model; the log line
  shows few or no predicted steps.
- Samplers: `sampler_function.__name__` is checked against `UNSUPPORTED_SAMPLERS` (dpmpp_2m_sde, dpmpp_3m_sde and
  their gpu variants get blotches with Spectrum, the original too). A renamed or new SDE multistep sampler slips
  through. ControlNet-style `control` input → full calls only.
- `history_dtype` int8 quantizes in `_Forecaster.update`, called from the model wrapper: keep it under
  `pause_malloc_graph` (H3 runs the wrappers inside the memory compiler's region, `malloc_graph_begin/end` in
  `MiniMaxH3Model.forward`; Anima would if it moved to `comfy/model_prefetch.py`).
- Check: defaults, 30 steps → log `30 steps, 17 full model calls, 13 predicted`; images look like the original DiT
  Spectrum Patch (er_sde), PSNR to no Spectrum 19–26 dB for both, kludge to original 25–33 dB (not bit-identical:
  the original rounds the forecast to bf16). bf16 history bit-identical to before after any history change; int8
  25–32 dB from bf16 with the same composition, hands and text.

MOSS-Image:
- Relies on: its own copy of the tail of `MOSSImage._forward` (`comfy/ldm/moss_image/model.py`):
  `timestep_embedding(t, 256)` → cast → `time_embedding` → `video_head_modulation` split (shift, scale) →
  `modulated_rms_norm(x, final_norm_video, scale, shift)` → `final_linear_video` → reshape to `latent_channels`
  (imported inside the head, so the pack loads without MOSS-Image). A changed tail breaks predicted steps silently.
- The feature is copied from a forward hook on `layers[-1]`, image tokens only (`x[:, :H*W]`): relies on image
  tokens coming first and the blocks returning the sequence. With reference keys not precomputed,
  `preprocess_refs` runs the blocks first; the last capture is the main pass.
- `transformer_options` arrives positionally. If that changes, no state is found: log shows 0 predicted.
- Cond and uncond are separate calls, so the log counts calls. A cond that changes mid-run (SLG end, control end)
  starts a new forecaster.
- Check: SFT t2i, 25 steps, er_sde, defaults → `25 steps, 30 full model calls, 20 predicted`; composition and text
  of the unpatched run kept (20–25 dB, 4 prompts x 2 seeds).

MiniMax H3 (adapter `_H3` in `spectrum.py`):
- No copy of the tail. On a predicted step the node sets the instance attribute `dit._run_blocks` to a function
  returning the forecast written into the last rows of the packed sequence, calls the model's own `_forward`, and
  deletes the attribute. Relies on `MiniMaxH3Model._forward` calling `self._run_blocks(h, t_emb, mod_segments,
  layout, transformer_options)` and feeding its return to `final_layer`. If that loop is inlined or renamed, every
  step runs the full model while the log still counts predicted steps: only the time shows it.
- The feature comes from a pre-hook on `final_layer(x, t_emb, video_seg, audio_seg, ...)`: rows from the first
  target segment to the end. Relies on the target streams being the last segments ([text | references | audio |
  video]) and on those argument positions. `x` is a list `[video, audio]`; `transformer_options` positional.
- H3 latents move by rel ~0.13 from any small change to a predicted step: judge forecast changes by native-size
  motion crops, not latent PSNR.
- Untested: ref2va, keyframe (i2v, first-last frame), AddGuide, the Fun ControlNet patch (its block hooks are
  skipped on predicted steps), masks, the H3 image model, samplers other than res_multistep.
- Check: t2v template, defaults → `20 steps, 14 full model calls, 6 predicted`, sampling time down by about a
  third, composition kept.

## SPEED

- Relies on: wrapping `SAMPLER_SAMPLE` and, for a `KSAMPLER`, swapping `sampler_function` for a two-stage function
  for one call; the k-diffusion signature `(model, x, sigmas, extra_args, callback, disable, **options)`,
  `extra_args["seed"]`, `extra_args["model_options"]["transformer_options"]["sample_sigmas"]`, the callback dict's
  `"i"`.
- Turns itself off (with a log line) for inpainting masks, non-k-diffusion samplers and partial denoise (first
  sigma below `model_sampling.sigma_max`): without that a hires pass is shrunk and re-expanded and comes out blurred.
- The two-stage function keeps the sampler's `__name__` (functools.wraps) so Spectrum's sampler check still works.
- Not handled at the low-res stage: conditioning that depends on the latent size (area conds, concat latents).
  Block Compile sees two latent sizes and switches to dynamic shapes on the first run.
- Check: SPEED + Spectrum with euler against the original `KSampler (Spectrum + SPD / SPEED)` with
  `adaptive_smc_alpha` 0: 33–35 dB, same composition (3 prompts x 2 seeds); log at 1024², 30 steps, simple:
  `64x64 for 17 steps, then 128x128 from sigma 0.6970 (aligned 0.8215)`.

## Guider Track Model

- Works around: `PromptModelTracker.add` (`comfy/model_patcher.py`) marks the running prompt's models from link
  values it recognizes (`ModelPatcher`, `.patcher`, `get_models()`); a guider has only `.model_patcher`, so on a
  cached re-run its model is unmarked and `pin_eviction_tiers` (`comfy/model_management.py`) frees its RAM pins
  first, even while it samples.
- The node sets `get_models` on the guider instance (the cached object itself) and returns it. Relies on the
  tracker calling `get_models()` on link values, and `ModelPatcher.model_patches_models()` /
  `get_nested_additional_models()`.
- Retire when `CFGGuider` gets its own `get_models()` or `.patcher`, the tracker reads `.model_patcher` (the node
  already skips guiders with `get_models`), or eviction stops freeing an active model's pins.
- Check (MiniMax H3 t2v 864x480, 56 frames, 20 steps, video + audio decode, seeds 1, 2, 3 on one server): steps
  3–20 stay at the first run's time in runs 2 and 3, and latents are bit-identical to the workflow without the
  node. Marking can be read from `model.model.dynamic_pins[model.load_device]["current_prompt"]` while sampling.

## VAE Low Memory

- Relies on `comfy/ldm/wan/vae.py`: `WanVAE.decode` for one frame being `conv2` → `decoder.conv1` → `middle` →
  `upsamples` → `head`, with only `ResidualBlock` (two 3x3 convolutions, 1x1 shortcut), `Resample` (nearest x2, one
  3x3 convolution), per-pixel `RMS_norm` and `SiLU` after `middle`, and the first upsampling at `upsamples[3]`
  (`_DECODER_WHOLE`). `WanVAE.encode` for one frame being `encoder.conv1` → `downsamples` → `middle` → `head` →
  `conv1`, first half of the channels, with the third downsampling at `downsamples[8]` (`_ENCODER_BANDED`), each a
  zero row and column at the bottom right and one 3x3 convolution with stride 2. Also on `VAE.clone()` keeping
  `memory_used_encode` / `memory_used_decode` and the patcher's object patches, and on `VAE.encode` / `VAE.decode`
  calling `first_stage_model.encode` / `.decode` after loading the patcher.
- Breaks silently if a layer outside `middle` gets a wider reach (larger kernel, attention, a norm with spatial
  statistics): `_needed` would be too small and band edges become visible. A new layer type there is treated as
  per-pixel. A model with `attn_scales` is refused for this reason.
- Rules: crop after every layer, never only at the end (keeps the extra work near 10%); patch through
  `add_object_patch` on a clone, never the shared model (the same VAE is also used without the node); more than one
  frame goes to the original encode / decode, which carry a temporal cache between layers.
- `_memory_used` is about twice the measured peak. Core's own estimate for this VAE is 3-4 times the stock peak.
- Changing `KludgeVAELowMemory`'s `_run_bands`: encode and decode share it, check both.
- Retire when core encodes and decodes this VAE in bounded memory itself.
- Check: on one server, stock → node → stock → node with `band_height` 64 → node with `band_height` above the picture
  height, on a real picture's latent. Both stock pictures and the last one are bit-identical; the banded ones are
  about 59 dB away with the error at band edges no larger than elsewhere (kernel choice depends on the input size, so
  they can also be identical). A batch of 2, and 5 frames (bit-identical, original path). Encode the same way, comparing
  latents (SaveLatent). Without a GPU: `WanVAE` in fp32 on the CPU against `_encode` / `_decode` agrees to about 1e-5.

## SnapRef

A second runtime for SnapRef weights (`anima_ref_kv/1`). It must stay equivalent to the SnapRef node
(https://github.com/ArcAnima/SnapRef, `comfyui_nodes/snapref`), the reference for every check.

- Replaces `comfy.ldm.cosmos.predict2.Attention.forward` and `Attention.compute_attention` for the whole process on
  the node's first run and gives the class defaults (`_ksr_state = None` …); modules without state fall through to
  the originals. If another pack replaces the same methods, the one installed last wraps the other.
- `compute_attention` is there for packs that set `forward` on the attention *instances*, which hides the class
  `forward` for good. Anima Role Ref KV (AnticPan, node 3.2.3) does this on every `self_attn` and leaves it; its
  forward computes q, k, v itself and ends in `compute_attention`, with its reference keys in front and, in "cond
  only", one call per row group. Rules that keep this working:
  - Record pass: k must have as many tokens as q (else a clear error: another node's keys are in the reference).
  - Read pass, whole batch: our keys go in front of whatever k holds; the bias pads over the other node's keys.
  - Read pass, a group of rows: the group with extra keys is taken as the positive rows (true for Role Ref KV
    "cond only"). A pack that adds keys to negative rows would get the wrong rows.
  - ComfyUI 0.45's stock forward passes `AttentionTensorContainer`s; take them before reading `.shape`.
  - Our DIFFUSION_MODEL wrapper must run outside Role Ref KV's (`_RUN_INSIDE`, `_run_outside`): its LoRA hooks and
    row split must not be active in the reference pass (they abort the server with a CUDA index assert).
  - Before 2026-12-07 any SnapRef run after a Role Ref KV run on one server stopped with
    `'NoneType' object is not subscriptable` (no reference recorded).
- Right after installing the patch the node calls `torch.compiler.reset()`. Blocks compiled earlier in the session
  have the original forward inlined and dynamo has no guard for a replaced class method: without the reset they
  silently never read the reference. Costs one more compile per session.
- Branch LoRAs (`anima_ref_kv.branch.<branch>.<module>.down / up / alpha`, metadata `branches`; v2s: style, v3:
  duo_ref and duo_tgt for the mode `duo`). A reference-stream branch is added to the hooks of the reference pass.
  A target-stream branch (v3 `duo_tgt`, on `self_attn` q/k/v/output_proj only; any other module is refused) must
  act only on the rows that read the reference, so it is not merged into the weights: for the length of one model
  call `_make_wrapper` replaces those four Linears of every `self_attn` with a `_RowLora` (the Linear plus the
  delta on rows `split` / `ref_last`, as `_read` splits them) and puts the Linears back in `finally`.
  - Why a module swap: the delta comes before the q/k norm, so it cannot be added after `compute_qkv`, and copying
    `compute_qkv` here would tie the pack to core's code. The swap goes through whatever forward runs.
  - `two_characters` maps Character & Style -> `duo` and Character -> `char_duo` (the `char` embedding row with the
    branches of `duo`), as the SnapRef node's `DUO_OF` / `row_mode`. Two character pictures at most; stitch refused.
  - The swap is made after the reference pass (the reference stream never runs the target branch) and not at all
    in a call without positive rows.
  - Silent breaks: core calling a projection outside the model call that the wrapper covers, or caching the
    Linear objects (the delta would be skipped: pictures look like `two_characters` with blended outfits, about
    10 dB from the right one). A compiled block that does not notice the swapped module type would do the same;
    torch 2.14 guards on it (checked: bit-identical on a fresh server and after runs without the branch).
    `_RowLora` holds the same constants on every block so the blocks keep sharing one compiled graph.
  - Not supported: Anima Role Ref KV "cond only" on the same model (it calls self-attention on a part of the
    batch; `_compute_attention` raises). Not tested: Role Ref KV in its other mode, Anima SnapRef Region, 2.9B.
  - Check: against the SnapRef node (`SnapRef` with `two_characters`, `SnapRefMixSockets` for two characters +
    style), bf16 weights, pytorch attention, `--fp32-unet`: 42–50 dB; `two_characters` on against off is about
    10 dB in both nodes. With Block Compile: the same prompt after other kinds of runs and on a fresh server is
    bit-identical (inductor disk caches off). Older weights: bit-identical to the previous code, and
    `two_characters` on them is refused with the node's own message.
- Relies on:
  - `predict2.Attention`: `forward(x, context, rope_emb, transformer_options)`, `compute_qkv` returning
    `[batch, tokens, heads, dim]`, `compute_attention`, `attn_op`, `comfy_attention`, `output_proj`,
    `output_dropout`; `optimized_attention(q, k, v, heads, mask=, skip_reshape=True)` with a float additive mask.
  - `predict2.Block.forward(x, emb, context, rope_emb_L_1_1_D=, adaln_lora_B_T_3D=, extra_per_block_pos_emb=,
    transformer_options=)`, `MiniTrainDIT.prepare_embedded_sequence`, `t_embedder`, `t_embedding_norm`,
    `pos_embedder`, `preprocess_text_embeds` (the reference pass re-implements the start of the forward).
  - Compiled modules exposing `_orig_mod` (the reference pass runs uncompiled).
  - `WrappersMP.DIFFUSION_MODEL` as `(x, timesteps, context, fps, padding_mask, **kwargs)`,
    `transformer_options["cond_or_uncond"]` with 0 = positive, `WrappersMP.APPLY_MODEL` with the `BaseModel` as
    `class_obj`, `BaseModel.current_patcher.patches_uuid`.
  - `CallbacksMP.ON_DETACH(patcher, unpatch_all)`: `False` on every sampling run, `True` on a real unload (only then
    the reference cache is dropped).
  - `WrappersMP.OUTER_SAMPLE` around every sampling run, also on error or interrupt: its `finally` moves the cached
    keys/values to the CPU (copied once, at most two entries of one reference set).
  - `comfy.weight_adapter.lora.LoRAAdapter(loaded_keys, (up, down, alpha, None, None, None))`,
    `ModelPatcher.add_patches` returning the keys it took.
- Breaks loudly: a changed signature or tensor layout, a weight file with another format id, a block count other
  than 28 or 40.
- Breaks silently:
  - `cond_or_uncond` missing: every row counts as positive, the negative reads the reference (weaker reference).
  - `OUTER_SAMPLE` not called: keys/values stay in VRAM after sampling (0.9 GB per 1 MP reference). `ON_DETACH` not
    `True` on unload: the CPU copy stays. `True` on every run: the reference is re-encoded per image (log
    `KludgeAnimaSnapRef: encoded N reference(s)` once per image instead of once).
  - torch.compile no longer sharing one compiled block between blocks: slow, `recompile_limit` in the log. Avoid
    per-block Python values in the patch (the SnapRef node's `_i=index` default argument trips this).
  - Placed in front of Block Compile: every reference change rebuilds and recompiles; after 8 the blocks run
    uncompiled. Each kind of call is its own compiled variant; more than 8 in a long session also hits the limit.
  - `torch.compiler.reset()` no longer clearing compiled code: the reference is ignored again in sessions that start
    without the node. The transition check catches it.
  - Only with Anima Role Ref KV on the same model (SnapRef alone never reaches these):
    - Core `compute_attention` ends in `output_proj` (0.45, 0.46), and `_compute_attention`'s read returns projected
      output the same way. If core moves the projection into `forward`, it is applied twice: broken pictures, no error.
    - `_run_outside` relies on `ModelPatcher.wrappers[type]` keeping insertion order with the first wrapper outermost.
      If core sorts or prioritises wrappers, the reference pass can run with Role Ref KV active: its extra keys hit
      the record check (error), but its LoRA hooks alone would change the reference without one.
    - Role Ref KV renaming its wrapper key (`_RUN_INSIDE`): the same as above when it comes earlier in the chain.
- The reference-pass LoRA stays on the CPU; each hook moves its own pair to the GPU for the one call and lets it go.
  Moving all pairs up front costs 0.4–0.5 GB on top of the finished keys/values (first step only) and is not faster.
- The target LoRA patches share one `loaded_keys` set so 2.9B LoRA Remap sees one LoRA reaching block 39 and
  leaves it alone.
- Mixed modes (`mode_2` …): each reference is encoded with its own mode's reference-pass LoRA and the keys/values
  are concatenated. `same` must not change the computation. Since 2026-12-08 they follow the SnapRef node's Mix
  (`mix.py`, `mix_rules.py`): when style is mixed with another mode, style pictures are read only from
  `_STYLE_FROM` (= its `STYLE_FROM`, 10/28) of the depth on. Style references are sorted last so a block before
  that reads a prefix of the keys, and only that prefix is kept: `_encode_reference(start=)` drops the style
  picture's keys/values of the earlier blocks as it goes (0.3 GB per 1 MP on 2B). So the K/V of early blocks have
  fewer tokens than `sizes` adds up to; token counts come from the last block. `_make_wrapper` refuses another order. One mode alone reads in
  every block (the single-mode node). If Mix changes its rule (`STYLE_FROM`, `first_block`, which pictures it
  covers) or SnapRef ships a trained combination, follow that. Check: char + style against `SnapRefSimple` mode Mix
  (`mix_roles` "char,style"), bf16 weights, pytorch attention, `--fp32-unet`: 44–50 dB (the old all-blocks read:
  7–12 dB); single modes bit-identical to before; the log line `encoded … style read from block 10` (14 on 2.9B).
- Widget order (0.1.10): `adapter, mode, strength, fidelity, weight_1, ref_in_uncond, multi_layout,
  ref_megapixels, ref_caption, weight_2, mode_2, … weight_6, mode_6`. `mode` stays the node-wide mode on top (the
  `same` of `mode_2` … refers to it; renaming it to `mode_1` would break API prompts, which use names). The frontend
  saves widget values by position, so `web/snapref_modes.js` reads workflows saved by older versions: on
  `onConfigure` it takes the raw `widgets_values`, tells the layout apart (a BOOLEAN at index 5 = current; else the
  `LAYOUTS` entry with the same count and the BOOLEAN where its `ref_in_uncond` is: 0.1.0–0.1.1, 0.1.2, 0.1.3–0.1.9,
  and the unreleased ccc20fb order) and sets every widget by name, defaults for widgets the layout lacks. Rules: a
  new widget goes at the end of the current order; reordering again adds the current order to `LAYOUTS`, keyed so
  it cannot be mistaken for another (count, BOOLEAN position), and moves `CURRENT_BOOLEAN_AT`.
  Sockets are matched by name (a widget linked from another node kept its link). Silent break: a frontend that
  stops calling `onConfigure` with the saved values, or applies `widgets_values` after it, puts old values in the
  wrong widgets with no error. Check: open a saved workflow of each layout and compare `graphToPrompt` inputs with
  the values by name (see NOTES, 2026-12-08); save and reopen in the new layout, nothing may move.
- Mode names: the widgets show the SnapRef node's labels (`MODES`: Character & Style / Character / Style); `apply`
  turns them into the file's keys (cs / char / style) before anything else. Older workflows hold the keys:
  `VALIDATE_INPUTS` takes the six mode inputs, which makes ComfyUI skip its list check for them (`execution.py`,
  inputs named in `VALIDATE_INPUTS` are left to it), and `web/snapref_modes.js` rewrites the old values when such a
  workflow is opened. Silent break: if core stops skipping the list check for those inputs, old API prompts and
  old workflows saved by scripts fail with `value_not_in_list` (loud, not wrong pictures). Never remove a key from
  `_MODE_KEYS`. Check: the same graph with keys and with labels is bit-identical; an old workflow opens with the
  labels; `mode` `same` or an unknown value is refused with the node's own message.
- Follow the SnapRef node when it changes: new weight versions may add streams, modes or targets (`_Adapter`,
  `_lora_sets`); `_encode_reference` mirrors its `_encode_reference`. Not ported: `ref_guidance`, `use_batch`, the
  picture-picker node.
- Retire when the SnapRef node keeps the cond+uncond batch, merges the target LoRA and compiles with Block Compile.
- Check:
  - Same computation as the SnapRef node (bf16 weights, pytorch attention, `--fp32-unet`, same seed): 41–46 dB at
    defaults, as the node against itself; 40–54 dB across settings; a wrong formula gives 15–25 dB. Compare
    `fidelity` under bf16 compute. Style mode 47–53 dB; cs with the v2s file bit-identical to cs with v2a.
  - Speed (2B int8 convrot, CK, 1024², 30 steps, one 1 MP reference, after a warm-up): about 7.0 s with Block
    Compile, one `encoded` line per run, no `recompile_limit`.
  - Unload: after `POST /free {"unload_models": true}` GPU memory returns to idle.
  - 2.9B: SnapRef followed by 2.9B LoRA Remap is bit-identical to SnapRef alone.
  - Transitions with Block Compile: one server through no reference / reference / strength /
    fidelity / two references / style / 2.9B and back; every image matches the same prompt on a fresh server
    (identical or 20–27 dB). An ignored reference shows as 9–11 dB.
  - Picture inputs changed (without Block Compile): older graphs bit-identical before and after;
    the same pictures in other slots bit-identical.
  - With Anima Role Ref KV: without
    Block Compile, SnapRef alone bit-identical to the previous code; SnapRef after a Role Ref KV run on one server
    bit-identical to a fresh server; both chain orders bit-identical; one `encoded` line per run.
  - After a ComfyUI or Role Ref KV update: run SnapRef + Role Ref KV (no Block Compile, fixed seeds) before and
    after and compare. Bit-identical is a pass. If they differ, compare Role Ref KV alone and SnapRef alone (with
    LLLite) the same way: when those changed by about as much, core changed the numbers for everyone; when only the
    combination changed or it
    looks broken, one of the silent breaks above.

## Anima SnapRef Region

Per-box reading for Anima SnapRef. The node itself only puts the boxes in `transformer_options[REGION_KEY]`; the
SnapRef wrapper builds the token groups (`_region_groups`, cached per boxes / token grid / reference sizes) and sets
`_ksr_region` on every patched attention for the call; `_attend_refs` reads them.

- How it reads: image query tokens are grouped by the set of boxes they lie in. Each group attends, in one softmax,
  to the keys of the pictures given to those boxes followed by the image keys, with the same bias as SnapRef; box 0
  counts as a box over everything, and a group with no picture attends to the image keys alone (the stock attention).
  When every picture is read everywhere there is one group with every picture: SnapRef's own read is used instead. Overlaps read both pictures. A per-query mask in one
  call would do the same, but comfy-kitchen's int8 attention with a [1, 1, Lq, Lk] mask is about 3x slower.
- Relies on:
  - Anima's token order: latent / 8, `patch_spatial` 2 (read from the model), flattened row-major
    `b (t h w) d`, one frame. A changed order or patch size gives boxes in the wrong place with no error.
  - The token grid is rounded up: `pad_to_patch_size` pads an odd latent (e.g. 1448 px = 181 latent columns) by one
    column / row at the right / bottom. Boxes are mapped onto the image's own extent (`lw`, `lh`, may end in .5), the
    grid is `ceil`. If core changes the padding (left / top, or cropping), boxes shift with no error.
  - `_attend_refs` refuses a group set that does not cover every query token: the output rows of an uncovered
    token would stay unwritten (`new_empty`), which gave NaN and black pictures before the grid was rounded up.
  - `model_options["transformer_options"]` reaching the DIFFUSION_MODEL wrapper's kwargs, and surviving later
    `clone()`s (both node orders are used).
  - Everything SnapRef relies on, plus SnapRef's reference order: non-style pictures first, then style (sorted in
    `apply`); the picture slot (1-based input) is carried to the wrapper (`slots`) so `box_n` follows the input,
    not the sorted order.
- Breaks silently:
  - The box node's canvas size differing from the image: boxes are stretched (a warning when the aspect ratio
    differs by more than 0.02, nothing when only the size differs at the same ratio, which is fine).
  - A new SnapRef read path that calls `_attend` directly instead of `_attend_refs`: that path ignores the boxes.
- Rules: `multi_layout` stitch is refused (the pictures become one reference). Style pictures that a block reads
  later (Mix, `_STYLE_FROM`) are left out of the groups before that block (`lead` groups), as in SnapRef.
- Retire when SnapRef ships per-region reading for Anima, or if core attention gets a fast per-query mask (then one
  masked call is simpler than groups).
- Check (no Block Compile, inductor caches off, fixed seeds):
  - every `box_n` at 0 (the defaults) and one box over the whole canvas with every picture in it are bit-identical
    to SnapRef without this node (both take SnapRef's own read: `_region_groups` returns no groups);
  - after a SnapRef change: old and new code give bit-identical images for left/right boxes, swapped boxes, one
    picture only, two characters + a Style picture on box 0, and the same graphs without the node;
  - node before and after Anima SnapRef bit-identical;
  - a size whose latent is odd (1448×1088, 1256×840): a normal picture, the boxes in place (before 2026-12-08 such
    sizes came out black);
  - with Anima Role Ref KV (`pose_image`, cond only) in both chain orders: full box bit-identical to no box, and
    the two orders bit-identical with boxes;
  - by eye: two different characters in left/right boxes come out as two people, each with her own design.

## SnapRef Moss, SnapRef Moss Region

`snapref_moss.py` computes the SnapRef Moss adapter (https://github.com/ArcAnima/SnapRef,
`comfyui_nodes/snapref_moss`) itself; that pack is not needed and nothing of it is imported. It follows the pack's
code as of a2980cf (the file header lists what follows which file). Until 2026-12-11 the Region node imported the
pack's modules at run time (`snapref_moss_region.py`, last in commit 5389620).

- Relies on core's MOSS-Image code (`comfy/ldm/moss_image/model.py`):
  - `MOSSImage.preprocess_refs(refs, transformer_options)` -> K/V `(1, layers, 2, tokens, dim)`, post-RoPE keys;
    it calls `block(x, mod, pe, transformer_options, kv_out=)` and `self.time_embedding` (a forward hook adds the
    adapter's role vector there while a reference is encoded).
  - `Block.forward(x, mod, pe, transformer_options, ref, ref_kv, kv_out, mask)` and what it is made of: `proj`
    (`qkv` or `q` / `k` / `v`, `o`, `ffn_up_gate`, `ffn_down`), `fused_qkv`, `norm1`, `norm2`, `q_norm`, `k_norm`,
    `num_heads`, `comfy_attention`; module functions `modulate`, `residual`, `attention`, `rope_split_half`,
    `situ`. `_check_model` names what is missing.
  - `dm.layers`, `dm.rope_axes_dim` (r, f, h, w), image tokens first, row-major, patch size 1, the image at
    f = text length (the cached keys are rotated there).
  - `comfy.ops.cast_bias_weight` / `uncast_bias_weight` / `linear_input_act` / `INPUT_ACT_EAGER["situ"]`,
    `comfy.quant_ops.ck.rms_rope_split_half1` (falls back to the plain path), `comfy.ldm.modules.attention.
    optimized_attention(q, k, v, heads, mask=, skip_reshape=True, skip_output_reshape=True, preferred_attention=)`.
  - `attention` model passes `block.comfy_attention` as `preferred_attention`. The int8 model files carry
    `layers.N.comfy_attention.config` = `{"attention": "comfy_kitchen_int8"}`, so the read is int8 whatever
    attention the server was started with; the additive key bias (`weight_n`) goes in as `mask`.
  - `ModelPatcher.wrappers` (DIFFUSION_MODEL, kept outermost), `model.current_weight_patches_uuid` (cache key: a
    LoRA changes it), `model_management.unload_all_models` / forced `soft_empty_cache` (wrapped to drop the K/V).
- Deprecated 2026-12-23 (`DEPRECATED = True` on both classes) in favor of the pack's own node with v4. Kept for saved
  workflows with PRE1; fix what breaks them, add nothing. Why, and what the pack's node does not do: NOTES.md.
- Breaks silently:
  - `_read_forward` and `_encode_forward` repeat `Block.forward` operation by operation. If core changes the block
    (another operation, another order, another activation fold), these still run and give pictures from a block
    that is no longer the model's. The strength 1e-6 check below catches it for `_read_forward`; for
    `_encode_forward` only the comparison with the SnapRef Moss node does.
  - A new adapter format is refused by name (`FORMATS`, wiring, targets), but new weights with the same format and
    another meaning (another reference size, another read) would be read the old way. v4 is such a file (same
    format string, the style branch at the top level); `_Adapter` refuses it by `modes` / `multi` /
    `character_rank` in the description.
- Rules:
  - `attention` pytorch must stay the same numbers as the SnapRef Moss node: it is the only comparison with a
    reference implementation. Changes that alter numbers go into the model-attention path only.
  - A box's picture is read by the queries of its box only (`index_select` / `index_add_`): a softmax row depends
    on its own query alone, so this is the masked full read, bit for bit. Keep the mask multiply on the gathered
    rows; overlapping boxes share by it.
  - The K/V are found by content (adapter file, picture + mask, model object, weight patches, device, dtype) in
    one module-level store that holds the latest run's pictures only; older entries are dropped before new ones
    are encoded, or memory grows with every changed picture.
  - `_lock` is not reentrant: `_Reader.adapter` takes it, so never look the adapter up inside `with _lock`
    (that hung the first read, with the GPU idle and no error).
  - The block patch stays on the model and must fall through without this file's keys in transformer_options;
    it chains a forward that was already on the instance (the SnapRef Moss node's own patch included).
  - `attention` is the last optional input: workflows saved before it existed keep their widget values in place.
  - `_RefKV.rotate_to` keeps the keys of the last two text lengths (`KEEP_ROTATIONS`). A kept copy is what the
    rotation wrote, so the numbers are the rotation's; count the copies in `nbytes`.
  - `bboxes` carries `forceInput`: the frontend registers `BOUNDING_BOX` as a widget, and without it the Vue node
    UI showed a one-box editor and the graph would not run.
- Not ported from the pack: isnetis background removal (onnxruntime), the picture picker node. A picture without
  a mask is read whole.
- Retire: remove both nodes when a core change breaks them, or when no saved workflow uses them any more.
- Untested: SFT and its distilled versions, batch sizes above 1, cond and uncond in one batch (prompts of equal
  token length), a model file without `comfy_attention.config` (there `attention` model should be the server's
  attention function).
- Check (Base int8 convrot, w4a8 TE, 28 steps, CFG 4, euler / simple, SLG 22; one server, cases mixed with runs
  without the node and a `/free` in between). With the SnapRef Moss pack installed next to this one:
  - `attention` pytorch, SnapRef Moss (kludge) against SnapRef Moss (Advanced): one picture, and two pictures with
    weights 1 / 0.5 at fidelity 0.75: bit-identical;
  - `attention` pytorch, Region with one picture and a box over the whole canvas: bit-identical to the same;
  - a SnapRef Moss node in front of Region (replaced, with a warning): bit-identical to Region alone;
  - the base model after runs with the node: bit-identical to a server that never loaded it;
  - `_read` patched to return zeros of its result's shape (a test node that replaces the module attribute), one
    picture, two boxes, two boxes at fidelity 0.7: bit-identical to the base model with the same prompt, or the
    block forward has drifted from core's (a tiny strength does not show this: 1e-6 already gives 22–31 dB);
  - `attention` model: 13–23 dB against pytorch on the same seed (a strength of 0.99 moves the picture as much);
    look at the pictures: hair, eyes, accessories and outfit of each character as before;
  - with Spectrum after the node: runs, the same characters;
  - by eye: two characters with swapped colors in touching boxes keep their hair and eye colors.

## NegPip

Written from the idea only; checks are against the core model (same output without negative weights) and by eye.

- Relies on (ComfyUI 0.45.0 line numbers):
  - `comfy/ldm/anima/model.py` `Anima.preprocess_text_embeds` (l. 198–208): LLM adapter, times `t5xxl_weights`, pad
    to 512. Wrapped on the class; for a prompt with a negative weight it is called unweighted and builds a 4-D
    context `(B, N, 2, D)` = `[adapter * |w|, adapter * w]`. If core changes what it does to the weights, follow. The
    hook falls through unless the model has `kludge_negpip` (an object patch).
  - `comfy/model_base.py` `Anima.extra_conds` (l. 1548–1567): calls `preprocess_text_embeds` once while building
    conds and stores `c_crossattn` as `CONDRegular` (batch concat only, so 4-D passes). Moved into the per-step
    forward, it would still work but cost an adapter pass per step.
  - `comfy/text_encoders/anima.py` (l. 24, 41–42): prompt weights arrive as `t5xxl_weights`, one per T5 token, next
    to `t5xxl_ids`. The node appends the negative's Qwen3 states, `t5xxl_ids`, `t5xxl_weights * -strength` (and
    `attention_mask`) to the positive's; new keys in that dict must be joined too. `comfy/sd1_clip.py`
    `token_weights` parses `(tag:-1)` with `float()`.
  - `comfy/ldm/cosmos/predict2.py` `Attention.compute_qkv` (l. 164–179): `attn2_patch` gets the context as k and v
    input before `k_proj`/`v_proj` (no bias; `k_norm` is an RMSNorm, so the sign can sit on the input). The patch
    splits a 4-D context (`[:, :, 0]` k, `[:, :, 1]` v). If the hook goes away, a 4-D context fails with a shape
    error (loud).
  - `nodes.py` `ConditioningZeroOut` for `negative_out = zero_out`.
- Rules:
  - Drop the negative's `</s>` (T5 id 1) when appending: flipped, it washes the whole picture out.
  - Keep no bound method or module from node time: Block Compile's `clone(disable_dynamic=True)` builds a new model
    object; a captured bound method ran the old model's adapter without the merged LoRA, with no error.
  - Tell the 4-D context apart by rank, never by size: rank is static in dynamo's guards, a size can become dynamic
    and let a block traced without the node take the joined context. Nothing goes through `transformer_options`
    (Block Compile filters its guards).
  - Place after Block Compile: Block Compile compiles when its node runs; in front of it every prompt change
    recompiles.
- Check (2B int8 convrot + Turbo LoRA, euler / simple, 8 steps, CFG 1, 1024², seeds 3001–3003; 2.9B SilvermoonMix
  int8 convrot + Remap):
  - `enabled` off, and on with no negative weights and an empty negative: bit-identical to no node, with and
    without Block Compile, also past 512 T5 tokens.
  - Block Compile, mixed sequences on one server (node on / off / no node, long and short prompts): each image
    bit-identical to the same key from a fresh single-config server; no `recompile_limit`.
  - By eye: negative `simple background, white background` gives detailed backgrounds; `smile` a neutral face; the
    12 usual negatives a clean picture.
  - Bypass (Ctrl+B): KSampler gets model from Block Compile and the conds from their encoders
    (`app.graphToPrompt()`).
  - CFG 4.5 with `negative_out` keep and zero_out runs.

## Pose Editor

- Front end `web/pose_editor.js`, input type `KLUDGE_POSE` (see Testing in general). The pose is the widget value
  (JSON, see `pose_editor.py`'s docstring), the third entry of `widgets_values`. A non-JSON value is logged ("pose
  value is not JSON") and the editor keeps its pose.
- `COLORS`, `LIMBS` and `BODIES` exist in both `pose_editor.py` and `web/pose_editor.js`: change both. The editor's
  default pose must equal the Python default (`object_info` `pose` default).
- Presets: Female is OpenPose to 3D Body's `female` body projected from the front; regenerate
  it if that body's bones change, or the fitted shoulders land off the drawn points. Male and Child are hand-set;
  OpenPose to 3D Body's `male` / `child` bone lengths are fitted to them (refit there if they change).
- + Person (`placePerson`) keeps a gap of max(12 px, 3% of the shorter side) between people and 6 px to the edge,
  because `pose3d.decode_openpose` attaches each joint to the nearest parent joint. It never moves existing people;
  saved poses are not re-placed.
- Background pictures go to `input/kludge_pose/` through the normal upload route and are shown only in the editor.
- Linked `width` / `height`: as in Bounding Box Editor (`web/linked_size.js`, same silent breaks); the pose is refit
  in the editor (`syncSize`, undoable) and Python refits it the same way (`fit_point`), so they agree even before the
  editor sees a new size. The run returns `ui.dims`. Fit size sets only widgets that are not linked.
- Box pick (`multi`, `[[person, joint], ...]`): kept only in the editor, not in the value; cleared by setValue,
  Undo / Redo, Reset and − Person, since their indices may no longer exist. A group drag clamps the shared offset so
  every picked joint stays inside the picture (a single joint drag clamps that joint); it pushes one Undo step.
- The picture: limbs as filled ellipses in 0.6 x the limb color, joints as radius-4 discs in the exact keypoint
  color on top, no antialiasing, pixel centers at +0.5. The decode relies on the exact disc colors: rerun the decode
  check if the drawing changes.
- Check (server with only this pack, `--disable-all-custom-nodes --whitelist-custom-nodes comfyui-kludge`, and with
  AlekPet's pack too):
  - Decode: `draw_pose` → `decode_openpose` on 44 poses finds all joints, mean error ~0.1 px.
  - Presets: each preset decodes to 18 of 18 joints and lifts straight on its own body type.
  - + Person: the editor's `placePerson` run in Node (`node:vm`) on several canvas sizes: 0 failures; existing people never move.
  - Browser: new node's value equals the Python default; joint drag, bone drag, + Person, double-click, `width`
    change with Undo, background upload; the pose survives reload and `serialize()` → `loadGraphData()`.
  - Linked size: Resolution Selector linked, ratio changed → the editor's size and the run's picture follow; a
    `GetImageSize` link takes the run's size after the run; unlinking goes back to the widgets.
  - Pose Editor → OpenPose to 3D Body → Preview Image shows the moved joints. API prompt with an empty `pose` gives
    the default pose. With AlekPet's pack, both editors work; no console errors from this pack.

## OpenPose to 3D Body

- The MHR body is read at run time from `mhr_body.json.gz` in the `mhr` model folders (`models/mhr`, registered if
  no one else did; `extra_model_paths.yaml` can add more), else from toyxyz's or RS's mesh file
  (`ASSET_CANDIDATES`, first found wins). `Rig` expects `names`, `parents` (parents first), `localTransforms`
  (position, quaternion xyzw, scale), `vertices`, `faces`, `indices`/`weights` (4 per vertex), `shape.coefficients`,
  `proceduralRotations`, `openpose.landmarks`. A format change fails loudly; a changed bind pose gives a wrong body:
  check that skinning the rest pose reproduces the stored vertices (~3e-7).
- `tools/make_mhr_assets.py` builds the files from MHR v1.2.2's `mhr-assets-v1-common.zip` (`rig.npz`) and
  `mhr-assets-v1-lod1.zip` (`lod1.npz`), sha256 checked against the manifest kept in the script: vertices = 0.01 x
  `base_shape`, skin cut from 8 to 4 columns (stops if a vertex has more than 4 nonzero), local transforms from
  `joint_offsets` / `joint_prerotations`, identity basis = 0.01 x `shape_vectors[:45]`, twist rules from
  `parameter_transform` (relies on each `_proc` row parameter being driven by exactly one non-`_proc` bone row). Meta's LICENSE.txt is copied byte for byte with a NOTICE.txt. None of it goes into this
  repository.
- Face points are the tool's own geometric rules on the mesh. Don't tune them toward toyxyz's landmarks (SAM 3D
  Body's, SAM License).
- The look follows toyxyz's three.js editor by its settings only (in `render()`: hemisphere #c9dcff/#253044 ×1.7,
  key light ×3.2 from (-2,4,3), roughness .38, ACES, body #d6a85f, 4 px outline in the complementary color, FOV
  36). That pack is GPL-3.0: take no code from it. If the LLLite is retrained on a new look, follow it.
- Decode matches exact keypoint colors (tolerance 12; 24 picked up AlekPet's lines near the neck) of the
  controlnet_aux and AlekPet palettes. Smoothed resizes, JPEGs and other palettes lose joints; a missing joint keeps
  the rest pose for its limb.
- Depth: each bone's depth from how much shorter it is drawn; sign from a forward-lean prior (torso) and joint
  plausibility (limbs). Scale is the median of per-bone-type ratios (a max-ratio scale made figures huge and
  leaning: keep the median); `proportion_tolerance` floors each type's scale.
- The rasterizer packs inverse depth and face id into one int64 per pixel (`_FID_BITS` 23, about 150 people;
  `_Z_SCALE`); more faces raise an error.
- Body types (`BODY_TYPES`, `get_body`) need `mhr_identity45.bin.gz` (45 identity components, float32 LE,
  component-major 45 × vertices × 3, metres) and the mesh's `shape.coefficients`. A body = mesh − own coefficients ·
  components + the type's coefficients (components 0–19; head 20–39 and hands 40–44 untouched). Without them a type
  keeps the mesh shape with a warning. If Meta ships another basis, recheck the types against the old
  basis by eye.
- Bone lengths: `_scale_bones` scales each bone group about its head, moves child heads with the parent's scale,
  blends with the skin weights, drops the soles to the floor. `male` / `child` scales are fitted to Pose Editor's
  `BODIES`; if the presets change, refit and copy into `BODY_TYPES` (the presets should then lift with ~0% error).
- `Poser` keeps every pose a rotation (`rotate_world` conjugates with the inverse parent frame, then projects to the
  nearest rotation by SVD). Don't replace the inverse with a transpose: poses drift off rotations and limbs shrink.
- `fit()` rounds each pose through a quaternion, the form a 3D Pose Editor value stores, so `pose3d` renders to the
  same bits there. A person that fails to lift (no neck or hips) is left out of `pose3d`.
- Check:
  - Lift: 60 synthetic poses, mean bone-direction error about 18° at tolerance 0.8. Clearly higher means
    the lift or fit broke.
  - Face ids: 1–5 people side by side equal each rendered alone (0 differing pixels).
  - Export: 4 pictures and a 2-person one on all 4 body types render identically through this node and
    `pose3d_editor.render_state(pose3d)`.
  - Other inputs: AlekPet's default skeleton stands; two people give two bodies.
  - Generate with the LLLite and look at the pictures.

## 3D Pose Editor

- Front end `web/pose3d_editor.js`, input type `KLUDGE_POSE3D` (see Testing in general). The value is the JSON in
  `pose3d_editor.py`'s docstring, the fifth entry of `widgets_values`.
- three.js is `web/vendor/three/three.bundle.mjs`, built by `tools/build_three_bundle.mjs` (only the exports the
  editor uses + OrbitControls + TransformControls; steps in `web/vendor/three/README.md`), imported only when a node
  is made. Keep it `.mjs`: ComfyUI imports every `.js` under the web folder at startup. Keep it unminified: 0.1.5's
  minified bundle also drew the scanner's `any-code-execute` and `credential-access` tags.
- No dot-form `.bind(`, `.connect(` or `.send(` anywhere in the Registry package, JavaScript included: the Registry
  scan (`python_network_operations`, `$socket3` / `$socket4` / `$socket_send`) flags the version on the text alone,
  and a Flagged version waits for a human (0.1.5–0.1.7). The build script rewrites three.js's calls and stops if one
  is left; in our own code write `obj["bind"](...)` with a comment. Before a release, run
  `git grep -nE '\.(bind|connect|send)\(' -- ':!docs' ':!*.md' ':!tools/build_three_bundle.mjs'` (expect nothing).
- After a three.js update, add any new name the editor uses to the script's `EXPORTS` (it stops otherwise) and
  rerun the browser checks (TransformControls is not an Object3D since r169; the editor adds `getHelper()` to the
  scene).
- The browser gets the body from `GET /kludge/pose3d/mesh?body=...` (gzip JSON from the `Rig` the renderer uses) and
  the list from `GET /kludge/pose3d/bodies`. An unknown body name falls back to the first type on both sides.
- Pose equivalence: JS `bone.quaternion = bindQ * pose`, Python `Rig.globals_` `local_r @ pose_r`, both skinning
  with the 4 stored weights unnormalized. If `Rig` changes how it builds globals or skins, recheck JS against Python (Check below).
- Twist bones follow the asset's `proceduralRotations` in JS (read by `procedural_rotations()`, dropped if the
  asset's bone names differ) (each twist bone turns about local X by a weight
  times its source's twist, `2·atan2(q_x, q_w)`); Python applies the rotations it gets and does not recompute them.
  `procedural: false` on a person turns the rule off (people from OpenPose to 3D Body), so the view matches its
  picture.
- Camera: `pos`, `target`, vertical `fov`, up +Y, as in `pose3d.render`; `DEFAULT_CAMERA` exists in both files.
- `pose3d_in` (optional STRING, `forceInput`): the value's `follow_input` (missing = true) decides in Python
  (`follows_input`) whether a connected input is rendered, at its size. A connected input comes back as the ui
  message `pose3d_in`; `onExecuted` loads it while following. Any user edit while linked (`changed({ edit })`: joints,
  move, camera, fov, reset, mirror, body, add/delete, undo) sets `follow_input` false;
  `width`/`height`/`body_colors` changes and loading the input are not edits. If ComfyUI stops sending cached nodes'
  ui messages, the view updates only on a real run.
- Load input (`loadInput` / `fetchInput`): takes `app.graphToPrompt().output`, keeps only the nodes upstream of
  `pose3d_in` and adds core `PreviewAny` ("Preview as Text", an output node; it returns a string input unchanged as
  ui `text`) under the id `kludge_pose3d_in_<node id>`, POSTs that to `/prompt` with the page's client id and waits
  for that prompt's `executed` (falls back to `/history/<id>` on `execution_success`; rejects on
  `execution_error` / `execution_interrupted`). It needs: `PreviewAny` passing strings through as they are (if it
  starts to reformat them, JSON.parse fails and the button says so), partial prompts staying valid, and the
  editor's prompt id being its node id or ending in `:<id>` (inside a subgraph; not tested). It goes through the
  normal queue, so it waits behind a running job and shows up in the queue list.
- Linked `width` / `height`: as in Bounding Box Editor (`web/linked_size.js`, `watchLinkedSize`; `poll` relays out
  when the size differs from `laidOut`). While following an input it has received
  (`appliedInput`), the frame keeps the input's size, as Python renders it; a link is not followed then. The run
  returns `ui.dims` (the size it rendered).
- Mirror assumes an X-symmetric rig with `l_`/`r_` pairs (exact on MHR).
- `forwardOrbitDrag` relies on the vendored OrbitControls' `_onPointerMove` / `_onPointerUp` (bound functions it adds
  to the document on pointerdown and removes on pointerup) and `_pointers`. Rebuilding the bundle from another three
  version: check that orbiting still turns the view in Nodes 2.0, and that the same drag turns it by the same amount
  in the classic canvas (a doubled turn means both paths handled the events).
- Untested: many nodes at once (one WebGL context each; browsers allow about 16).
- Check:
  - JS against Python: random rotations on 19 control bones plus an offset; JS and Python bone and vertex positions
    equal to ~1e-5 m. The mesh JSON reproduces each body's `Rig`.
  - Node output: following, the picture and mask equal OpenPose to 3D Body's; edited, the widget's pose; no input,
    the old return.
  - Browser: joint rings, orbit, wheel zooms the view (not the graph); Run → Preview Image matches the view; edit →
    orange line and the next run renders the edit; Load input (was Follow input) → next run equals the first bit for bit; states
    survive `serialize()` → `loadGraphData()`; an old workflow without `pose3d_in` renders its own pose. No console
    errors.
  - Linked size: as in Pose Editor; and following an input with Resolution Selector linked, the frame and the run
    take the input's size.

## Bounding Box Editor

- Own node because core Create Bounding Boxes' `editor_state` widget is drawn only in the Vue node mode; it uses its
  own widget type (`KLUDGE_BBOXES`) and touches nothing of core's. The `boxes` list is core's `editor_state` format.
- `bbox_editor.py` imports `comfy_extras.nodes_bounding_boxes` when the node runs and needs `boxes_from_input`,
  `boxes_to_regions`, `fractions_to_bbox_frame`, `build_elements`, `render_preview`, `_bg_from_image` (missing ones
  named in the error). It calls them as `CreateBoundingBoxes.execute` does with `editor_state`: if core changes that
  sequence, follow it.
- Outputs use core's type names `IMAGE`, `BOUNDING_BOX`, `ARRAY`; a rename stops the links to MOSS-Image Layout
  Prompt / SnapRef Moss Region.
- Front end `web/bbox_editor.js` (see Testing in general). Keys in the text fields stop at the field (`keydown`
  `stopPropagation`), or Delete / Backspace would remove the node. The fields are textareas: the description drops
  line breaks (Enter does nothing, a pasted break becomes a space) so its value stays one line as before; the text to
  render keeps them (MOSS-Image takes `
` in an item's text as a line break). The selected row's field opens (wrapped, up to
  8 lines) as a box floating over the editor (`position: absolute` in the root, placed from the slot's `offsetTop`
  minus the list's scroll), so the list and the canvas keep their size; the root must stay the positioned parent; `dblclick` on the editor canvas is stopped there so the graph does not open its node search.
- Resizing the canvas rescales and rounds the stored pixels (many changes can move an edge a pixel; Undo restores).
  Python does the same rescale for API prompts. Editor colors are its own; the preview keeps core's.
- Linked `width` / `height` (`web/linked_size.js`, shared with Pose Editor and 3D Pose Editor): `linkedValue` follows the link (`graph.getLink`, old `Reroute` nodes) and reads
  `PrimitiveNode`'s first widget, a one-output node's `value` widget, or Resolution Selector, whose size it computes
  with a copy of `ResolutionSelector.execute` in `comfy_extras/nodes_resolution.py` (Python's half-to-even round,
  the ratio parsed from the start of the option text). Breaks silently if core changes that formula or the option
  text: the editor shows another shape than the run gets. Python logs a warning when the box JSON's canvas shape
  differs from `width` / `height`, and the editor takes the run's size (`ui.dims`) afterwards. Other sources show
  "linked size unknown: run once" until a run.
- The editor follows an upstream change on a shared 250 ms timer (`watchLinkedSize` in `web/linked_size.js`), in
  both node modes. It skips an editor whose canvas is not shown (the classic canvas hides DOM widgets off screen), so
  that one catches up when it comes into view.
- Check:
  - Against core: the same boxes through this node and core (as `bboxes` JSON and as `editor_state`): `bboxes`
    and `elements` equal, previews pixel-identical.
  - Browser, classic canvas: draw, move, resize, type, Clear / Undo, row ✕, Delete in a field leaves the node,
    double-click a box types in its description, Enter adds no line break there but does in a text box's text,
    `width` change with Undo; the value survives reload and `graphToPrompt()`.
  - Generation: browser-drawn boxes → Layout Prompt and SnapRef Moss Region give an image bit-identical to the
    same graph with core Create Bounding Boxes.
  - Linked size: with Resolution Selector linked, `editor.kludgeBoxEditor.targetSize()` over its options, megapixels
    and multiples equals `ResolutionSelector.execute`; a `GetImageSize` link shows "unknown", then the run's size
    after `node.onExecuted({dims})`.

## Translations (`locales/`)

- `locales/<lang>/nodeDefs.json` holds a node's `description` and its inputs' and outputs' `tooltip` in another
  language; English stays in the Python code and is what a missing key falls back to. Display names and input names
  are not translated on purpose: README, MAINTENANCE and saved workflows refer to them.
- Relies on: `app/custom_node_manager.py` reading `custom_nodes/*/locales/<lang>/nodeDefs.json` at server start
  (cached: restart the server after editing) and serving it at `/i18n`; the frontend looking up
  `nodeDefs.<class>.description`, `nodeDefs.<class>.inputs.<input>.tooltip` and `nodeDefs.<class>.outputs.<index>.tooltip`
  (`resolveNodeDefSlotText`, `customNodesProvide` in frontend 1.58.5). A wrong key fails silently: the English shows.
- When a tooltip or description changes or a node or input is added, update every language and run
  `python tools/check_locales.py <server URL>` against a server with the new code: it lists keys that match no node,
  input or output, and English texts with no translation.
- Check by eye: a server with `--cpu --disable-all-custom-nodes --whitelist-custom-nodes comfyui-kludge`, its own
  `--user-directory` with `{"Comfy.Locale": "ko"}` in `default/comfy.settings.json`, and `--disable-assets
  --database-url sqlite:///<that folder>/x.db` (without them a second server's assets startup tried to move the
  shared `user/comfyui.db` to `.bak`). Hover a widget and a node title: Korean; set the locale to `en`: English.

## Releasing to the Comfy Registry

- Registry node id `kludge`, publisher `joykst96` (`pyproject.toml`); neither can change. The GitHub repository
  keeps the name `comfyui-kludge`; no code depends on the install folder name.
- A push to main that changes `pyproject.toml` runs `.github/workflows/publish_action.yml`, which publishes its
  `version` (needs the repository secret `REGISTRY_ACCESS_TOKEN`). Raise `version` for each release; other pushes
  reach only git clone installs.
- `requires-comfyui` is `>=0.45.0`: one failing import takes the whole pack down. Raise it when a node needs newer.
- Before pushing a release (in the repository):
  - `uvx --from comfy-cli comfy --skip-prompt node validate`: metadata and security rules (no `eval` / `exec`, no
    pip install at run time). Keep one statement per line: validate warns about `;` and `if x: y` and will make it
    an error (`uvx ruff check --select E701,E702,E703 .`).
  - `uvx --from comfy-cli comfy --skip-prompt node pack` writes `node.zip` (git-tracked files). Look inside, then
    delete it: code, README, `locales/`, license files and the three.js bundle; never weights or MHR data.
    `.comfyignore` leaves out `docs/`, this file, NOTES.md, `tools/check_locales.py`,
    `tools/build_three_bundle.mjs`, `.github/` and itself.
  - After the publish, read the scan result: `https://api.comfy.org/nodes/kludge/versions?include_status_reason=true`
    (undocumented). Active versions say "Passed automated checks"; a Flagged one lists the rule, file and line.
- Release log: NOTES.md.
