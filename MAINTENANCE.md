# Maintenance notes

Known risks and what to check after updating ComfyUI, comfy-kitchen or torch.

Tested with ComfyUI 0.43.0, comfy-kitchen 0.2.40, torch 2.14.1+cu130 (2026-10-29; Spectrum and SPEED 2026-11-01).
Spectrum on MOSS-Image and on MiniMax H3: ComfyUI 0.45.0, comfy-kitchen 0.2.41 (2026-11-18).
Guider Track Model: ComfyUI 0.45.0, comfy-aimdo 0.6.0 (2026-11-18).
SnapRef: ComfyUI 0.45.0, comfy-kitchen 0.2.41, torch 2.14.1+cu130, SnapRef node 87bdacd, weights v2a (2026-11-20);
style mode with SnapRef node 39e6b32, weights v2s PRE1 (2026-11-24); reference cache as in node 68f635b (2026-12-01).
NegPip: ComfyUI 0.45.0, comfy-kitchen 0.2.41, torch 2.14.1+cu130 (2026-11-29).
SnapRef Moss Region: ComfyUI 0.45.0, comfy-kitchen 0.2.41, torch 2.14.1+cu130, SnapRef Moss node 24d0564, adapter
snapref_moss_v1_pre1 (2026-12-05).
Pose Editor: ComfyUI 0.45.0, frontend 1.58.5 (2026-12-04). OpenPose to 3D Body: ComfyUI 0.45.0, MHR release v1.2.2
(body files from `tools/make_mhr_assets.py`), LLLite anima_3dpose_outline_7000 (2026-12-04).
Bounding Box Editor: ComfyUI 0.45.0, frontend 1.58.5 (2026-12-05).
Recheck after updating any of these. The quickest check for each node is listed with it.

## Block Compile — the stopgap one, steps off ComfyUI's direction

- Turns off dynamic VRAM, ComfyUI's current memory system. The core TorchCompileModel node does
  the same today, but ComfyUI's own speed path under dynamic VRAM is the block CUDA graphs in
  `comfy/model_prefetch.py`, so this node lives outside that.
- The CK fix bypasses the `AttentionTensorContainer` path ComfyUI is moving to. That path frees
  q/k/v right after quantizing them; the plain path used here keeps them a bit longer
  (same output, a little more temporary memory).
- Relies on internals: `comfy.ldm.modules.attention.attention_comfy_kitchen_int8`, its
  `__wrapped__` and `container_function`, and the module-level `optimized_attention`.
- Retire or patch when:
  - the original AnimaBlockCompile works with `--use-ck-attention` (container path became
    compile-safe) → delete the CK routing block;
  - ComfyUI offers compile with dynamic VRAM on → follow that instead of `disable_dynamic=True`.
- Check: CK + this node must compile without the "Cannot access data pointer of Tensor" error,
  and its uncompiled output must stay bit-identical to plain CK.

## 2.9B LoRA Remap — fits the standard LoRA flow, but can fail silently

- Relies on internals: `ModelPatcher.patches` entries being
  `(strength_patch, adapter, strength_model, offset, function)`, adapters of one LoRA file sharing
  one `loaded_keys` set (`comfy/lora.py`), keys named `diffusion_model.blocks.N....`, and
  `unet_config` `image_model` / `num_blocks`.
- If the `loaded_keys` sharing changes, LoRAs can't be told apart and a native 2.9B LoRA could
  be moved by mistake without any error.
- The block table comes from the 2.9B model layout, not from ComfyUI; it only changes if a new
  2.9B base with a different insertion pattern appears.
- Check: on a 2.9B model, 2B LoRA + this node must be bit-identical to the same LoRA converted
  to `*_29b`, and a `*_29b` LoRA + this node must be unchanged.

## INT8 Quantize — standard format, small own code

- Output is the standard `int8_tensorwise` (+ `convrot`) format loaded by ComfyUI's normal
  loader. If ComfyUI adds its own load-time int8 quantization, this node can simply be retired.
- Uses private comfy-kitchen helpers `_build_hadamard` / `_rotate_weight`
  (`comfy_kitchen.tensor.int8_utils`; they lived in `comfy_kitchen.tensor.int8` before). If they
  move, the import fails. The rotation must match what ComfyUI applies at runtime, so keep using
  comfy-kitchen's helpers rather than a local Hadamard.
- Quantizes in fp32 on purpose: comfy-kitchen's public `TensorWiseINT8Layout.quantize` gave
  slightly higher weight error in testing and isn't bit-identical to comfy-model-tools files.
- Relies on internals: `model.cached_patcher_init == (comfy.sd.load_diffusion_model,
  (unet_path, model_options))` from Load Diffusion Model, and ComfyUI calling the factory again
  with `disable_dynamic=True` (block compile does this).
- Layer selection mirrors comfy-model-tools defaults for Anima (2-D block linears, min side
  ≥ 256, llm_adapter excluded). If that tool changes its defaults, fresh files will differ from
  this node; that's expected, not a bug.
- Check: node output must be bit-identical to a file made by comfy-model-tools
  (`quant_int8_convrot.py`, default options) for the same model.

## Spectrum — re-implements the end of the Anima (and MOSS-Image) forward; swaps `_run_blocks` on MiniMax H3

Tested 2026-11-01 against ComfyUI-Spectrum-KSampler 2.13.0.

- On predicted steps the node runs its own copy of the tail of `MiniTrainDIT._forward`
  (`comfy/ldm/cosmos/predict2.py`): `t_embedder[0]` → cast → `t_embedder[1]` → `t_embedding_norm`
  → `final_layer(x, emb, adaln_lora_B_T_3D=...)` → `unpatchify` → crop. If ComfyUI changes that
  tail (new modulation, another final layer argument), predicted steps go wrong silently.
- The feature is caught with a pre-hook on `final_layer`, inside a `DIFFUSION_MODEL` wrapper. Works
  with per-block compile; the core TorchCompileModel (whole model compiled) traces the wrapper and is
  not supported. If Anima moves to the memory compiler (`comfy/model_prefetch.py`), the copy is
  already made under `pause_malloc_graph`.
- Relies on `transformer_options` keys `sample_sigmas`, `sigmas`, `cond_or_uncond`, `uuids`, and on
  the flow model getting sigma 1.0 as 0.99997 (matched with a 1e-4 tolerance). If steps stop being
  found, every call runs the full model: the log line then shows few or no predicted steps.
- ControlNet-style `control` input → full model calls only.
- Plain Spectrum only: the original's mod guidance, SEA scheduling and CFG corrections are not ported.
- Samplers (2026-11-01, 3 scenes each, 100% crops): euler, er_sde, euler_ancestral, dpmpp_2m, uni_pc,
  heun, dpmpp_sde clean. dpmpp_2m_sde(_gpu) gets iridescent blotches and dpmpp_3m_sde breaks up; the
  original DiT Spectrum Patch does the same, so it is the method, not this code: a predicted step
  can't react to the noise injected the step before, and the multistep correction amplifies that.
  The node checks `sampler_function.__name__` against `UNSUPPORTED_SAMPLERS` and stays off for them;
  a renamed or new SDE multistep sampler would slip through. Multi-call samplers: off-grid
  (midpoint) calls always run the full model, so dpmpp_sde gains little (18 vs 20 s); heun predicts
  26 of 59 calls.
- Extra VRAM (memtrace peak, 2B, batch 1): +512 MB at 1024², +1152 MB at 1536² with
  `history_size` 100; +256 / +576 MB with 8, which looked the same at 100% (25-28 dB vs 100).
- Also checked: 2.9B with a 2B LoRA + Remap + compile (LoRA applied), batch 2, CFG 1, 20 and 50
  steps (`20 steps, 14 full, 6 predicted`; `50 steps, 22 full, 28 predicted`), hires 2-pass on the
  same patched model (each pass gets its own forecast), five 1536-area buckets.
- Check: with defaults and 30 steps the log says `30 steps, 17 full model calls, 13 predicted`. Next
  to the original DiT Spectrum Patch (same settings, er_sde) the images look the same and both sit
  in the same PSNR range against no Spectrum (19-26 dB, 3 prompts x 2 seeds); kludge vs original is
  25-33 dB. Not bit-identical: the original rounds the forecast to bf16.

### Spectrum on MOSS-Image

The node picks the architecture from the model's attributes (`ARCHS` in `spectrum.py`); forecaster,
window rule and sampler wrapper are shared with Anima.

- On predicted steps it runs its own copy of the tail of `MOSSImage._forward`
  (`comfy/ldm/moss_image/model.py`): `timestep_embedding(t, 256)` → cast → `time_embedding` →
  `video_head_modulation` split into (shift, scale) → `modulated_rms_norm(x, final_norm_video,
  scale, shift)` → `final_linear_video` → transpose/reshape to `latent_channels`. If ComfyUI changes
  that tail, predicted steps go wrong silently. `modulated_rms_norm` and `timestep_embedding` are
  imported from ComfyUI inside the head, so the pack still loads on a ComfyUI without MOSS-Image.
- There is no module call between the blocks and the head, so the feature is copied from the output
  of the last block (`layers[-1]` forward hook), image tokens only (`x[:, :H*W]`; text and reference
  tokens follow). Relies on the image tokens coming first in the sequence and on the blocks returning
  the sequence. When the reference keys are not precomputed, `preprocess_refs` runs the blocks first;
  the last capture is the main pass.
- `MOSSImage.forward` hands `transformer_options` to the wrappers positionally (Anima: keyword). If
  that changes the node finds no state and every call runs the full model (log: 0 predicted).
- Forecasters are per cond, like Anima. MOSS-Image runs cond and uncond as separate calls (different
  text lengths), so the log counts calls, not steps: `25 steps, 30 full model calls, 20 predicted`.
  A cond that changes mid-run starts a new forecaster and costs a few full calls: SLG ending at 50%
  gives `33 full, 17 predicted`, the depth control ending at 60% `36 full, 14 predicted`.
- Text: at defaults one small text block came out garbled on 1 of 5 seeds of the layout template
  (with and without SLG; t2i posters, Base + SLG, edit and depth control were clean). The block is
  still forming during steps 6-10; `warmup_steps` 10 kept it intact (`flex_window` 0 and
  `tail_actual_steps` 6 did not).
- Measured (SFT int8, 1024², CK, no patch → Spectrum defaults): t2i 25 steps er_sde 10.40 → 6.5 s,
  Base + SLG 10.5 → 7.2 s, layout + SLG 11.4 → 7.8 s (8.9 s with `warmup_steps` 10), edit LoRA
  30 steps euler 16.1 → 9.7 s, depth control LoRA 10.4 → 7.7 s. Extra VRAM not measured; one
  feature is about 25 MB at 1024² (4096 tokens × 3072, bf16), 30 of them at defaults.
- Check: SFT t2i, 25 steps, er_sde, defaults → log `25 steps, 30 full model calls, 20 predicted`,
  and the image keeps the composition and text of the unpatched run (20-25 dB, 4 prompts x 2 seeds).
  Anima output must not change when this part is edited (bit-identical before/after).
- SPEED and Block Compile are not for MOSS-Image. SPEED runs but garbles text at the default
  handoff (18 of 25 steps at low resolution with the shift 5 schedule), and the settings that keep
  text are only 9-12% faster. Per-block compile gained 2% (the blocks are already fused
  comfy-kitchen kernels) and needs a comfy-kitchen patch to trace.

### Spectrum on MiniMax H3

Same forecaster, window rule and sampler wrapper; `_H3` in `spectrum.py` is the adapter.

- No copy of the model tail here. On a predicted step the node sets an instance attribute
  `dit._run_blocks` (shadowing the method) to a function that writes the forecast into the last rows
  of the packed sequence and returns it, calls the model's own `_forward`, and deletes the attribute
  again. Embed, timestep table, `final_layer` (PDD heads included) and unpatchify stay ComfyUI's
  code. Relies on `MiniMaxH3Model._forward` calling `self._run_blocks(h, t_emb, mod_segments, layout,
  transformer_options)` and using its return value as the input of `final_layer`. If the blocks loop
  is inlined or renamed, the attribute is never called: every step then runs the full model while
  the log still counts predicted steps, and the time does not drop.
- The feature is caught with a pre-hook on `final_layer(x, t_emb, video_seg, audio_seg, ...)`:
  rows from the start of the first target segment to the end. Relies on the target streams being the
  last segments of the pack ([text | references | audio | video]) and on those argument positions.
  `final_layer` only reads the target rows, so the other rows of the returned sequence don't matter.
- `x` is a list `[video, audio]` and `transformer_options` comes positionally (like MOSS-Image).
- One model call per step (BasicGuider, no CFG): `20 steps, 14 full model calls, 6 predicted`.
  Turbo models at 8 steps or fewer predict nothing (`warmup_steps` 6 + `tail_actual_steps` 3).
- Feature size is rows x 5376 in bf16: 76 MB for 864x480 2 s, about 165 MB for 5 s, about 400 MB for
  1344x768 5 s; up to 14 are kept at 20 steps. Measured peak: +1.0 GB (2 s), +2.2 GB (5 s).
  The model is larger than a 16 GB card and streamed by dynamic VRAM, so that memory is taken from
  the weights; lower `history_size` if steps slow down.
- `history_dtype` int8 (added 2026-12-03): `_Int8` keeps one absmax scale per channel; the newest
  `INT8_KEEP` (2) features stay bf16 because they carry weights around +1.3 and −0.25..−0.6. Offline
  on dumped H3 features the forecast moves by about 1e-3 (bf16 rounding is 1.6e-3); per-token scales
  were 3-5x worse (outlier channels), keeping only the newest one bf16 was 2-4x worse, int8 step
  differences gained nothing. 1344x768 5 s: sampler peak 5,673 → 3,951 MB, same speed.
  The quantizing happens in `_Forecaster.update`, called from the model wrapper; H3 runs the
  DIFFUSION_MODEL wrappers inside the memory compiler's region (`malloc_graph_begin/end` in
  `MiniMaxH3Model.forward`), so it must stay under `pause_malloc_graph` (a test without it reported a
  false 912 MB peak: pool memory is not counted and is reused by the next call).
  H3 latents move by rel ~0.13 from any small change to a predicted step (1e-3 random noise does the
  same), so judge forecast changes by native-size motion crops, not latent PSNR.
  Check: bf16 output bit-identical to before; int8 on H3 t2v 864x480 bit-identical to the test node
  (`output\h3_accel\nodes\h3test\histq.py` mode `plain:i8:col:2`). Done 2026-12-03 together with
  Anima (8 images, 1024² and 1536²) and MOSS-Image SFT (8 images) through
  `output\spectrum_int8\run.py`: bf16 bit-identical to the committed code (run with the change stashed),
  int8 25-32 dB from bf16 with the same composition, hands and text; peak allocation Anima 953 → 729 MB
  (1024²), 2,100 → 1,596 MB (1536²), MOSS 836 → 592 MB.
- Measured (fl2va int8, t2v, 864x480, res_multistep, simple, 20 steps): 2 s 28.7 → 18.9 s, 5 s
  69.5 → 50.1 s. Video keeps composition and motion (23-27 dB), audio waveform correlation with the
  unpatched run 0.98.
- Not run: reference (ref2va) and keyframe (i2v / first-last frame) conditioning, AddGuide, the Fun
  ControlNet patch (its block hooks are skipped on predicted steps), masks, the H3 image model,
  samplers other than res_multistep.
- Check: t2v template settings with defaults → log `20 steps, 14 full model calls, 6 predicted`,
  the sampling time drops by about a third, and the video keeps the composition of the unpatched
  run. Anima and MOSS-Image output must not change when this part is edited.
- Block Compile and SPEED are not for H3. Per-block compile runs but is 35% slower (8 GB of the
  20 GB model is offloaded and the compiled blocks wait on the transfers; the blocks are fused
  comfy-kitchen kernels already). SPEED needs a version that shrinks only the video stream of the
  packed latent; a rehearsal worked but changes composition and makes the audio louder.

## SPEED — swaps the sampler function for one call

- Wraps `SAMPLER_SAMPLE`; when the sampler is a `KSAMPLER` it temporarily replaces
  `sampler_function` with a two-stage function (low-res sigmas, expand, re-spaced full-res sigmas)
  and restores it afterwards. Relies on the k-diffusion call signature
  `(model, x, sigmas, extra_args, callback, disable, **options)`, on `extra_args["seed"]` and
  `extra_args["model_options"]["transformer_options"]["sample_sigmas"]`, and on the callback dict's
  `"i"`.
- Turns itself off (with a log line) for inpainting masks, non-k-diffusion samplers and partial
  denoise (first sigma below `model_sampling.sigma_max`). Without that check a hires pass at denoise
  0.5 (starts at sigma 0.75) shrank and re-expanded the upscaled image and came out blurred.
- The two-stage function keeps the sampler's `__name__` (functools.wraps) so Spectrum's sampler
  check still works when SPEED is outside it.
- Conditioning that depends on the latent size (area conds, concat latents) is not handled at the
  low-res stage.
- Changes the composition: content tags hold, pose and camera tags (lying, from above, drawing bow) can get
  lost at the low-res stage.
- Block Compile sees two latent sizes, so torch.compile switches to dynamic shapes on the first run
  (longer first compile).
- Measured with CK + int8 + Block Compile, er_sde 30 steps (no patch → Spectrum / SPEED /
  SPEED + Spectrum): 2B 1024² 6.58 → 3.98 / 5.28 / 4.95 s, 2B 1536² 17.53 → 10.43 / 10.23 / 9.10 s,
  2.9B 1024² 9.24 → 5.52 / 7.73 / 6.62 s. At 1024² the low-res stage is too small to use the GPU well
  and only 2 of the 13 full-res steps get predicted, so Spectrum alone wins there. 1536-area
  buckets (1536², 1344x1728, 1728x1344, 1152x2048, 2048x1152): 16.3-16.6 → 9.7-10.0 / - /
  9.0-9.5 s, all coherent.
- Works with every k-diffusion sampler tried (the 8 above for Spectrum, plus dpmpp_2m_sde and
  dpmpp_3m_sde_gpu with SPEED alone); multistep samplers restart their history at the handoff.
  With 20 steps the full-res stage has 8 steps and Spectrum predicts none of them.
- Check: SPEED + Spectrum with `euler` must stay close to the original `KSampler (Spectrum + SPD /
  SPEED)` with `adaptive_smc_alpha` 0 (33-35 dB, 3 prompts x 2 seeds; same composition), and the log
  shows `64x64 for 17 steps, then 128x128 from sigma 0.6970 (aligned 0.8215)` at 1024², 30 steps,
  simple scheduler.

## Guider Track Model — works around a gap in ComfyUI's prompt model tracking

- What it fixes (ComfyUI 0.45.0, dynamic VRAM): `PromptModelTracker.add` (`comfy/model_patcher.py`)
  marks the models of the running prompt from the values that flow into nodes about to execute. It
  knows a `ModelPatcher`, an object with `.patcher` and an object with `get_models()`; a guider
  (`comfy.samplers.CFGGuider`) has only `.model_patcher`. On a cached re-run (new seed, loader and
  guider node cached) the sampled model is left unmarked, and `pin_eviction_tiers`
  (`comfy/model_management.py`) frees the `weights` RAM pins of unmarked models first, even while
  that model is sampling.
- It only shows when three things meet: the model is larger than VRAM (part of it is streamed from
  RAM pins every step), RAM is nearly full (an idle text encoder keeps its pins), and something asks
  for new pins (a video VAE decode pushes model pages out of VRAM). Then the model's own pins are
  dropped and re-read from the file each step.
- The node sets `get_models` on the guider instance (the cached object itself, not a copy) and
  returns it. Relies on internals: the tracker calling `get_models()` on link values, and
  `ModelPatcher.model_patches_models()` / `get_nested_additional_models()`.
- Retire when: `CFGGuider` gets its own `get_models()` or `.patcher`, or the tracker starts reading
  `.model_patcher` (the node already skips guiders that have `get_models`), or the eviction tiers
  stop freeing the pins of a model that is active.
- Check (MiniMax H3 t2v 864x480, 56 frames, 20 steps, video + audio decode, seeds 1, 2, 3 on one
  server): steps 3-20 must stay at the first run's time in runs 2 and 3 (1.30 s here; without the
  node 2.9 and 3.7 s), and the latents must be bit-identical to the same workflow without the node.
  Whether the model is marked can be read from
  `model.model.dynamic_pins[model.load_device]["current_prompt"]` during sampling.

## SnapRef — class-level patch of the Anima self-attention; another project's weight format

- What it is: a second runtime for SnapRef weights (`anima_ref_kv/1`). It must stay equivalent to the
  SnapRef node (https://github.com/ArcAnima/SnapRef, `comfyui_nodes/snapref`), which is the reference
  for every check below. Tested against node commit 87bdacd with `snapref_v2a.safetensors`, and against
  39e6b32 with `snapref_v2s_pre1.safetensors` (style mode, 2026-11-24).
- Replaces `comfy.ldm.cosmos.predict2.Attention.forward` for the whole process the first time the node
  runs, and gives the class the defaults `_ksr_state = None` etc. Modules whose `_ksr_state` is None
  (everything except a model being sampled with this node) fall through to the original function. If
  another pack replaces the same method, the one installed last wraps the other; the SnapRef node
  patches per instance and is not affected.
- Right after installing the patch the node calls `torch.compiler.reset()`. Blocks compiled earlier in
  the session (a generation without this node, then the node switched on) have the original forward
  inlined, and dynamo has no guard that notices a replaced class method: without the reset they keep
  running and never read the reference, with no error, no warning and no recompile. This was a bug in
  the first version of the node (found 2026-11-24). The cost is one more compile, once per session.
- Weight versions: v2s adds mode-gated branch LoRAs (`anima_ref_kv.branch.<branch>.<module>.down / up /
  alpha`, metadata `branches`). Only branches of the reference stream are supported; they join the hooks
  of the reference pass, so the target forward and its speed do not change. A target-stream branch
  would have to act only on the rows that read the reference, which a merged LoRA cannot do: the node
  raises an error for such a file in that mode instead of rendering something else.
- Relies on internals:
  - `predict2.Attention`: `forward(x, context, rope_emb, transformer_options)`, `compute_qkv` returning
    q/k/v as `[batch, tokens, heads, dim]`, `compute_attention`, `attn_op`, `comfy_attention`,
    `output_proj`, `output_dropout`; module-level `optimized_attention(q, k, v, heads, mask=,
    skip_reshape=True)` taking a float additive mask (Comfy Kitchen int8 attention does).
  - `predict2.Block.forward(x, emb, context, rope_emb_L_1_1_D=, adaln_lora_B_T_3D=,
    extra_per_block_pos_emb=, transformer_options=)` and `MiniTrainDIT.prepare_embedded_sequence`,
    `t_embedder`, `t_embedding_norm`, `pos_embedder`, `preprocess_text_embeds` (the reference pass
    re-implements the start of the model forward).
  - `torch.compile` modules exposing `_orig_mod` (the reference pass must run uncompiled).
  - `WrappersMP.DIFFUSION_MODEL` called as `(x, timesteps, context, fps, padding_mask, **kwargs)`,
    `transformer_options["cond_or_uncond"]` with 0 = positive, `WrappersMP.APPLY_MODEL` with the
    `BaseModel` as `class_obj`, `BaseModel.current_patcher.patches_uuid`.
  - `CallbacksMP.ON_DETACH` called as `(patcher, unpatch_all)`: `unpatch_all=False` on every sampling
    run (the model is handed to another clone), `True` on a real unload. The reference cache is dropped
    only on `True`.
  - `WrappersMP.OUTER_SAMPLE` around every sampling run, also when it ends with an error or an interrupt:
    its `finally` moves the cached keys/values to the CPU. The CPU copy is made once; later runs only
    upload it and drop the GPU side. At most two entries (SPEED's low-resolution stage and the full size,
    or the two sizes of a hires pass) of one reference set, only the one being read on the GPU.
  - `comfy.weight_adapter.lora.LoRAAdapter(loaded_keys, (up, down, alpha, None, None, None))` and
    `ModelPatcher.add_patches` returning the keys it took.
- What breaks loudly: a changed signature or tensor layout (TypeError / shape error on the first step),
  a weight file with another format id, a model with another block count than 28 or Anima 2.9B's 40.
- What can break silently:
  - `cond_or_uncond` missing or renamed: every row is treated as positive, so the negative branch reads
    the reference too (weaker reference, like `ref_in_uncond`).
  - `OUTER_SAMPLE` no longer called: the keys/values stay in VRAM after sampling (0.9 GB per 1 MP
    reference), during VAE decode and in workflows without the node. `ON_DETACH` no longer firing with
    `True` on unload: the CPU copy (system RAM, same size) is kept. If it starts firing with `True` on every run: the reference is encoded again for every
    image (about 0.4 s and a higher step-1 memory peak); the log line
    `KludgeAnimaSnapRef: encoded N reference(s)` then appears once per image instead of once.
  - torch.compile no longer sharing one compiled block between blocks: correct but slow, with
    `torch._dynamo hit config.recompile_limit` in the log. The patch avoids per-block Python values on
    purpose (the SnapRef node's `_i=index` default argument is what trips this).
  - Placed in front of Anima Block Compile it still works, but every change of the reference rebuilds
    the model (`model.clone(disable_dynamic=True)`) and recompiles; after 8 rebuilds in one server the
    recompile limit is reached and blocks run uncompiled. Keep it after Block Compile.
  - Each kind of call is its own compiled variant of the block (no reference, reference, with a
    strength / weight / fidelity mask, every row reading, another model instance). A long session that
    goes through more than 8 of them reaches torch's recompile limit; later variants then run
    uncompiled (correct, about 1 s slower per image). Seen once in a 13-prompt test that changed
    everything; a server restart clears it.
  - The compiled-before-patch case above: if `torch.compiler.reset()` stops clearing compiled code, or
    dynamo starts caching across it, the reference is ignored again in sessions that begin without the
    node. The transition check below catches it.
- The target LoRA patches share one `loaded_keys` set so that 2.9B LoRA Remap sees them as one LoRA
  reaching block 39 on a 2.9B model and does not move them.
- Follow the SnapRef node when it changes: new weight versions may add streams, modes or targets
  (`_Adapter`, `_lora_sets`), and the reference pass (`_encode_reference`) mirrors its
  `_encode_reference`. Not ported: `ref_guidance`, `use_batch`, the simple picture-picker node.
- Retire when the SnapRef node itself keeps the cond+uncond batch, merges the target LoRA and compiles
  with Block Compile.
- Check (scripts used on 2026-11-20 are in the portable's `ComfyUI/output/snapref/`):
  - Same computation: bf16 weights, pytorch attention, `--fp32-unet`, same seed, this node against the
    SnapRef node. 1 step / 30 steps PSNR was 46.0 / 41.0 dB at defaults, the same as the SnapRef node
    against itself with another batch layout (45.8 / 41.2 dB), and 40–54 dB for char, strength ±1, two
    references, weights, stitch, ref_megapixels + caption and ref_in_uncond. A wrong formula gives
    15–25 dB. `fidelity` has to be compared under bf16 compute (the SnapRef node only fades the negative
    rows under fp16 / bf16; in fp32 it behaves as ref_in_uncond): 27 dB there, with equal distances to
    the default (9.5 dB) and to ref_in_uncond (16.1 / 16.2 dB) for both nodes.
  - Speed, Anima 2B int8 convrot, CK, 1024², 30 steps, one 1 MP reference, after a warm-up image:
    7.0 s with Block Compile (6.2 s without the node), 8.0 s without compile (7.2–7.9 s over runs), one
    `encoded` log line for the whole run and no `recompile_limit` line. The SnapRef node took 12.9–15.5 s
    there and failed with Block Compile.
  - Unload: after `POST /free {"unload_models": true}` GPU memory must return to the idle level
    (1.3 GB here after a run with two references that had 7.0 GB in use).
  - Reference cache (`memcache.py`, `memcache2.py`, 2026-12-01, against the code before it, 58b092b): 12
    images without Block Compile are bit-identical (one, mixed, two with weight, stitch, fidelity, SPEED;
    first image and cached reference); with Block Compile 14 of 14 (three pictures, SPEED) and 12 of 12
    (six pictures, another set each time) are bit-identical when the servers run with
    `TORCHINDUCTOR_FX_GRAPH_CACHE=0 TORCHINDUCTOR_AUTOGRAD_CACHE=0`. With torch's on-disk cache on, the
    same comparison gave 15.5–24 dB, also between runs that differ only in that cache: do not judge
    from it. After KSampler 2,177 MB is allocated for every number of pictures (before: 3,065 with one,
    4,839 with three, 7,501 with six). SPEED: 2 `encoded` lines per session instead of 2 per image.
    Cost: uploading the copy, 0 to +0.03 s with one picture, +0.3 s with three, +0.6 s with six.
  - 2.9B: SnapRef followed by 2.9B LoRA Remap must be bit-identical to SnapRef alone.
  - Transitions with Block Compile (`transitions.py`): one server runs no reference → reference → no
    reference → strength → other seed → fidelity → two references → another picture → style → 2.9B
    without and with reference → back, and a second server starts with the reference. Every image must
    match the same prompt on a fresh server: identical, or 20–27 dB (see the next point). An ignored
    reference shows as 9–11 dB. 13 of 13 and 8 of 8 matched; before the reset was added, the seven
    2B reference prompts that followed the no-reference start were all wrong.
  - Do not expect bit-identical images between server runs with Block Compile. After the first run with
    another reference size, the same first prompt on fresh servers gave a different image than before
    (22–27 dB apart, the same picture to the eye) and then stayed at that new result in 4 of 4 fresh
    servers. The likely cause, not isolated: torch keeps on disk which tensor dimensions changed size
    (`automatic_dynamic_local_pgo` is on, cache in `%TEMP%\torchinductor_*`) and compiles later
    processes with those dimensions dynamic.
  - Mixed modes (`mode_2`, `mode_3`, 2026-11-24) are this pack's own addition, with no counterpart in
    the SnapRef node to check against: each reference is encoded with the reference-pass LoRA of its own
    mode and the keys/values are concatenated as for several references of one mode. The weights were not
    trained for it: in a small test (a char picture and style pictures, scene-only prompt) the character held
    and the art style followed three of four style pictures clearly, while outfit details and skin tone
    drifted more than with one mode. With `same` (the
    default) the computation must not change: the single-mode checks above gave the same numbers after
    it was added. If SnapRef ships a trained character + style combination, follow that instead.
  - Six picture inputs (`image` … `image_6`, 2026-11-27; three before): the new inputs are appended
    after the older optional inputs so that saved workflows keep their widget order; keep appending.
    Check when the inputs change, without Block Compile so that runs are bit-reproducible
    (`ext_check.py`): the graphs of the older inputs (mixed modes with three pictures, one picture in
    cs, two with a weight and strength, stitch, fidelity 0.6) must be bit-identical before and after,
    and the same pictures in other slots (1, 4, 6 and 1, 5) bit-identical to slots 1, 2, 3 and 1, 2.
    Memory grows with every picture (about 0.9 GB per megapixel): six at 1 MP reached 15.9 GB on a
    16 GB card and times became erratic; that is expected, not a regression. Six pictures at 1 MP: 10.7 s
    per image with the same pictures, 17 s when they change for every image; at `ref_megapixels` 0.5, 8.0 s.
  - Several characters and styles (2026-11-27, by eye): two or three pictures of different characters with a
    scene-only prompt blend into one design; a sentence per character in the prompt (hair, eyes, outfit) keeps
    them apart, though small items (glasses, eye color) still wander between them. Pictures of one style add
    up in strength (three at weight 0.35 look like one at weight 1); beyond one or two, the faces and skin
    tones of the style pictures start to show. A full-body view among the pictures fixes the lower body.
  - Style mode (v2s): same-computation check as above, 47–53 dB for style, style with two pictures and a
    weight, style with strength and style with ref_in_uncond; cs with the v2s file must be bit-identical
    to cs with the v2a file. Speed with Block Compile 7.05 s, the same as cs.

## SnapRef Moss Region — imports another pack's internals; replaces MOSS block forwards per instance

- What it is: the read of SnapRef Moss (https://github.com/ArcAnima/SnapRef, `comfyui_nodes/snapref_moss`) done once
  per layout box. Everything except the read is that pack's code, imported from `sys.modules` at run time
  (`_pack()`: module names ending in `snapref_moss.nodes`, `.core.runtime`, `.core.attn`, `.core.lora`, `.core.adapter`,
  `.core.imaging`). Made against the pack at commit 24d0564 with `snapref_moss_v1_pre1.safetensors`.
- Relies on the pack's internals, listed in `_NEEDED` (the node checks they exist and names the missing ones):
  - `nodes`: `adapter_path`, `adapter_files`, `_prepare(model, vae, dm, Picture, background)` -> `Reference`,
    `Picture`, `matting.status()`.
  - `core.runtime`: `install(dm)` (its per-instance block patch, which serves the encoding pass under `ENC_KEY`),
    `Reader(adapter, refs, strength=, uncond_scale=, base_model=)` with `encode(dm, device, dtype, to)` ->
    `RefCache` (`keys_values(i)`, `rotate_to(f)`, `total`, `nbytes`), `_weights_uuid`, `_bias`, `_lam_on`, `_get_ops`,
    `adapter.on(device, dtype)`; `_Run(...).rows(B, to)`, `_project_qkv`, `_ref_heads`, `_add_rows`, `model_token`;
    the block attribute `_srm_index`; the wrapper key `snapref_moss` (removed when a SnapRef Moss node is on the model).
  - `core.attn.read_additive`, `heads_merge`; `core.lora.add_delta`.
  - Through the pack: MOSS-Image `Block.forward(x, mod, pe, transformer_options, ref, ref_kv, kv_out, mask)`,
    `dm.layers`, image tokens first in the sequence, in the latent's row-major order with patch size 1.
- `_read_forward` is a copy of the pack's `_read_forward` with the read looped over the readers. If the pack changes
  its read (another increment, another order of operations), port the change here: the one-picture check below
  catches it as a difference.
- The block patch wraps the pack's patch per instance (`_kmr_prev`, `_kmr_installed`) and falls through to it when
  this node's key is not in `transformer_options` or the pack is encoding. Both stay on the model object for the
  session; they only act on calls that carry their keys.
- The references' K/V (282–511 MB each at 1024 px pictures) live in the node's reader, not in the pack's shared
  store, and are dropped with ComfyUI's `unload_all_models` / forced `soft_empty_cache` (Free model, `/free`).
- Quickest check (`ComfyUI/output/moss_snapref_region/kludge_verify.py` in the author's setup; Base int8 convrot,
  w4a8 TE, 1024², 28 steps, CFG 4, euler / simple, SLG 22):
  - one picture, a box over the whole canvas (grow 64): bit-identical to SnapRef Moss (Advanced) with that picture;
  - `weight_2` 0 bit-identical to the same graph without picture 2;
  - after `/free` and with a SnapRef Moss node in front (replaced, with a warning): bit-identical to the plain run;
  - by eye: two characters with swapped colors in two touching boxes keep their hair and eye colors.
- Results of the first test (2026-12-05): two and three characters, touching, overlapping and small boxes, 3 seeds
  each; hair and eye colors held in every image, small items mixed where boxes overlap and on small far-apart
  figures; `grow` 1 + `feather` 3 let a hair clip leak across touching boxes on 3 of 3 seeds. `weight_n` drops
  fast: at 0.5 only the character's hair color was left. Sampling +3% against
  SnapRef Moss with the same pictures (0.559 -> 0.578 s per step, two pictures), the same K/V memory.
- `bboxes` carries `forceInput`. The frontend registers `BOUNDING_BOX` as a widget (a one-box x/y/width/height
  editor); without `forceInput` the Vue node UI (Nodes 2.0) showed that editor and the graph would not run
  (2026-12-05). Core nodes that take bboxes use `force_input=True` the same way. Checked on frontend 1.58.5: in
  Nodes 2.0 the input is a plain socket, workflows saved before the change load with their values in place, and
  the image is bit-identical to the run before the change.
- Not tried: Spectrum together with it, SFT, other resolutions than 1024², boxes from another canvas size.

## NegPip — class-level hook on Anima's text embedding, an attn2_patch in the DiT cross-attention

- Written from the idea only (NegPiP); there is no other implementation to compare against inside this
  repository. Checks are against the core model itself (same output without negative weights) and by eye.
- Relies on core code (ComfyUI 0.45.0 line numbers):
  - `comfy/ldm/anima/model.py` `Anima.preprocess_text_embeds` (l. 198–208): runs the LLM adapter, multiplies
    by `t5xxl_weights`, pads to 512 tokens. The node wraps it on the class (once, the first time the node
    runs) and, for a prompt with a negative weight, calls it unweighted and builds a 4-D context
    `(B, N, 2, D)` = `[adapter * |w|, adapter * w]`. If core changes what the function does to the weights
    (stops multiplying, normalizes them), the hook must follow. The hook falls through unless the model
    instance has `kludge_negpip` (set by an object patch), so other models in the process are untouched.
  - `comfy/model_base.py` `Anima.extra_conds` (l. 1548–1567): calls `preprocess_text_embeds` once while the
    conds are built (inference mode) and puts the result in `c_crossattn` as `CONDRegular` (batch concat only,
    so a 4-D tensor passes). If core moves the call into the per-step forward, the hook still runs (same
    function) but costs an adapter pass per step.
  - `comfy/text_encoders/anima.py` (l. 24, 41–42): Qwen3 weights forced to 1.0, the prompt weights arrive as
    `t5xxl_weights`, one per T5 token, next to `t5xxl_ids` in the conditioning dict. The node appends the
    negative's Qwen3 states, `t5xxl_ids` and `t5xxl_weights * -strength` to the positive's (and
    `attention_mask`, which Anima does not read today). If the Anima conditioning dict changes keys, the join
    must follow. `comfy/sd1_clip.py` `token_weights` parses `(tag:-1)` with `float()`.
  - `comfy/ldm/cosmos/predict2.py` `Attention.compute_qkv` (l. 164–179): `attn2_patch` gets the context as both
    k and v input before `k_proj`/`v_proj` and may replace them. The node's patch splits a 4-D context
    (`[:, :, 0]` to k, `[:, :, 1]` to v) and leaves a 3-D one alone. `k_proj`/`v_proj` have no bias and `k_norm`
    is an RMSNorm, which is why the sign can sit on the input. If the patch hook moves or goes away, a 4-D
    context reaches `k_proj` and fails with a shape error (not silently).
  - `nodes.py` `ConditioningZeroOut` for `negative_out = zero_out` (zeroes the Qwen3 states, keeps the T5 ids).
- The negative's `</s>` (T5 id 1) is dropped when it is appended. Flipped, it washes the whole picture out
  (soft, painterly, faded), in every way of joining tried; inline `(tag:-1)` never flips it.
- Joint adapter pass, not separate: the positive and the negative go through Anima's LLM adapter together.
  Also tried (2026-11-29): each through the adapter on its own, outputs joined (segment lengths in the
  conditioning dict, handed over by a second class hook on `model_base.Anima.extra_conds`). It kept more of the
  plain picture and removed less (2.9B: a real background on about 2 of 6 seeds vs 6 of 6; a smile left on 1
  of 6), and needed the extra hook and a custom conditioning key. Joint gives nearly the same pictures as
  writing the negative inline as `(tag:-1)`.
- Must not keep a bound method or module from node time: Anima Block Compile clones with
  `disable_dynamic=True`, which builds a new model object (`comfy/model_patcher.py` `clone`, l. 437–447) and
  copies the object patches. A version that captured `preprocess_text_embeds` as a bound method ran, with
  Block Compile and a LoRA, the old model's adapter without the merged LoRA weights, with no error.
- Block Compile and the 4-D context: the split must be told apart by tensor rank, not size. A version that
  doubled the feature dim (`(B, N, 2D)`) crashed (`int8_linear`: inner dimensions must match) after
  NegPip, then no node at another prompt length, then NegPip past 512 tokens: dynamo had seen both widths, made
  that dim dynamic, and a block traced for the model without the node (no split; the int8 linear is an opaque
  op that pins no size) took the doubled context. Rank is always static in dynamo's guards. Nothing is passed
  through `transformer_options`, whose guards Block Compile filters out.
- Place after Block Compile: Block Compile's `torch.compile` happens when its node runs and the APPLY_MODEL
  wrapper only swaps the compiled blocks in, so the clone NegPip makes keeps them. In front of Block Compile,
  every prompt change would re-run Block Compile (new clone, new compile).
- CFG above 1: a 4-D cond and a 3-D uncond don't batch together; 3.67 s to 4.68 s at CFG 4.5 (er_sde 30 steps,
  Spectrum, Block Compile, 2B).
- With Block Compile the first switch between prompts with and without negative weights recompiles once
  (2–4 s); after that about +0.08 s per image on 2B and none measurable on 2.9B (Turbo, 8 steps, 1024²).
- `strength` 0 is not the same as `enabled` off: the negative's tokens are still appended (at weight 0).
- Testing across servers: with Block Compile, a fresh server can reuse inductor's on-disk cache from an earlier
  server that traced a different shape, and then gives slightly different images (PSNR 23–28 dB, both fine)
  than a fresh server did before. Seen with and without this node. Bit-identity checks between servers are
  only valid with the same cache history, or with `TORCHINDUCTOR_FX_GRAPH_CACHE=0` and
  `TORCHINDUCTOR_AUTOGRAD_CACHE=0`; comparisons inside one server are not affected.
- Check (2B int8 convrot + Turbo LoRA, euler/simple, 8 steps, CFG 1, 1024², seeds 3001–3003; 2.9B =
  SilvermoonMix 2.9B int8 convrot + Remap; scripts `r1_verify.py`, `r2_more.py`, `q3_compare.py` in the
  2026-11-29 test folder):
  - `enabled` off, and on with no negative weights and an empty negative: bit-identical to no node, without
    compile and with Block Compile; also prompts past 512 T5 tokens.
  - Block Compile, one server each: no node then NegPip, NegPip then no node, toggling on/off/no node per seed,
    and long/short prompts interleaved with the node on and off: every image bit-identical to the same key
    from a fresh single-config server (same cache history); no `recompile_limit` lines. 12 different prompts
    in a row with the node on: steady 1.4–1.7 s, no recompile.
  - by eye: negative `simple background, white background` gives detailed backgrounds; `red neckerchief,
    red bow` gives other neckwear; `smile` a neutral face; the 12 usual negatives a clean picture (written
    inline at `:-1` without the node: smudged, washed-out). SCENES (20, 2B and 2.9B) with the 12 negatives:
    no broken image.
  - bypass (Ctrl+B, frontend 1.58.5): KSampler gets model from Block Compile, positive and negative from their
    own encoders (checked with `app.graphToPrompt()`).
  - CFG 4.5 default setup with `negative_out` keep and zero_out: runs without errors.

## Pose Editor — a custom widget in the frontend, drawing in Python

- Front end `web/pose_editor.js` uses only the public extension API: `app.registerExtension` with
  `getCustomWidgets` (a widget for the input type `KLUDGE_POSE`), `node.addDOMWidget(name, type, element,
  {getValue, setValue, getMinHeight})`, `nodeCreated`, `api.fetchApi("/upload/image")` and `api.apiURL("/view")`.
  No `scripts/utils.js` or other internal module. If a frontend update renames or drops one of these, the node shows
  a plain input socket for `pose` or no canvas; the value is still the JSON, so saved workflows keep their poses.
- The pose lives in the widget value (JSON, see `pose_editor.py`'s docstring) and is saved in `widgets_values` as the
  third entry. The backend accepts the custom type's value as is (ComfyUI validates only INT/FLOAT/STRING/BOOLEAN/COMBO
  widget values); a ComfyUI that starts checking unknown widget types would reject it. A value that is not JSON
  is logged ("pose value is not JSON") and the editor keeps its current pose.
- `COLORS`, `LIMBS` and `BODIES` exist twice, in `pose_editor.py` and `web/pose_editor.js`: change both. The editor's
  default pose must equal the Python default (`object_info` `pose` default), which the check below compares.
- Body presets: "female" is OpenPose to 3D Body's `female` body (`pose3d.get_body("female")`, the slim one)
  projected from the front (rest keypoints at their full 3D bone length, arms hanging instead of its A-pose),
  generated by `make_female_v2.py` in the test folder (`make_templates.py` made the first version from toyxyz's
  shipped mesh, a body type that no longer exists). If that body's bones change (`BODY_TYPES["female"]`, the mesh asset), regenerate it: a
  preset that no longer matches the body still stands straight but its shoulders land off the drawn points (the
  first version, 11% longer from neck to shoulder, put the fitted shoulders 8 px inside them at 512x768). "male" and "child" are hand-set proportions; OpenPose to 3D Body's `male` and `child` body types have their
  bone lengths fitted to them (see that section), so pick the same `body_type` there. Without it a child preset
  gives a small adult and a male preset a hip turned 15°.
- + Person (`placePerson` in `web/pose_editor.js`) looks for a spot whose bounding box keeps a gap of
  max(12 px, 3% of the shorter side) to every existing person and 6 px to the canvas edge. It tries the full preset
  size first, then 0.9x steps down to max(160 px, a quarter of the full size); at each size it prefers the floor
  line of a Reset person, then the most clearance, then the canvas center (x steps of W/256). If nothing fits at
  the smallest size it takes the least overlapping spot and returns `overlaps: true`, and the editor shows a red
  notice until the next edit. It never changes existing people, and saved poses are not re-placed. The gap matters
  because `pose3d.decode_openpose` attaches each joint to the nearest parent joint: people whose boxes touch get
  each other's joints. A wide first person leaves too little room on a square canvas (1024x1024, three women:
  the fourth gets the notice even at 195 px), which is the intended answer, not a bug.
- The picture: limbs as filled ellipses in 0.6 x the limb color, joints as radius-4 discs in the exact keypoint color
  on top, nothing antialiased, pixel centers at +0.5. `pose3d.decode_openpose` relies on the exact disc colors; if the
  drawing changes (antialiasing, blending the discs), run the decode check.
- Background pictures go to `input/kludge_pose/` through the normal upload route and are only shown in the editor.
- Not checked: the Vue node mode ("Nodes 2.0", off in this install), touch input.
- Check (server with only this pack, `--disable-all-custom-nodes --whitelist-custom-nodes comfyui-kludge`, and the
  full server with AlekPet's pack too):
  - `pose_editor.draw_pose` → `pose3d.decode_openpose` on 44 poses (1–3 people, 4 canvas sizes, joints jittered): all
    1494 joints found, mean error 0.12 px, max 2.3 px (where a disc overlaps another). With the body presets the same
    run finds 1492: one eye jittered to 0.5 px from the other eye in a small three-person picture, and its ear, which
    the decode attaches through the eye. Script: `output/pose_editor_20261204/t_decode.py`.
  - `t_presets2.py`: each body preset at 512x768 and 1024x1024 decodes to 18 of 18 joints (max 0.2 px) and lifts with
    no limb depth for female (2 cm on the legs for male), head pitch under 1 degree; `presets_sheet2.png` shows three
    straight, front-facing bodies (first female version, on the shipped mesh).
  - `t_fit.py` (512x768): each preset on its own body type decodes to 18 of 18 joints and lifts with limb depth
    under 1 cm; the fitted body's shoulders land within 1.4 px of the drawn points, hips within 0.2 px, wrists and
    ankles within 3 px. The female preset on toyxyz's shipped mesh (the old default body) was 5 px off at the shoulders. `fit_v2.png`.
  - `place_harness.mjs` runs the editor's own `placePerson` (imports and registration stripped, `node:vm`) adding up
    to 4 people (three women, or male, child, female) on 512x512, 512x768, 1024x1024, 1280x512 and 1536x640, plus a
    crowded 512x512; it fails if an existing person changes. `t_place.py placed.json` checks each of the 41 steps:
    without the notice, boxes at least 17 px apart, all inside the canvas, every person decoded with its own 18
    joints within 3 px, one 3D body per person. 0 failures; the notice came up on 4 steps (512x512 4th person both
    orders, 1024x1024 4th woman, the crowded case). In the browser (512x512, 1280x512) + Person placed people the
    same way, the red notice showed on the 4th at 512x512 and Undo cleared it.
  - Saved poses do not move when a preset changes: presets only fill a new node, an empty value, + Person and Reset.
    Three poses saved with the first female preset draw the same picture, pixel for pixel, before and after.
  - In the browser: a new node's `pose` value equals the Python default; dragging a joint, dragging a bone (moves the
    person), + Person, double-click (hides a joint; the output and the 3D body leave it out), changing `width`
    (pose rescaled, centered; Undo puts the width back) and a background upload all work; the pose survives a page
    reload and `app.graph.serialize()` → `app.loadGraphData()`.
  - Run Pose Editor → OpenPose to 3D Body → Preview Image: the moved joints show in the 3D body. An API prompt with
    an empty `pose` gives the default pose, one with joints missing (`null`) draws the rest.
  - With AlekPet's pack loaded, PoseNode and Pose Editor both show and work. No console errors from this pack.
  Done 2026-12-04.

## OpenPose to 3D Body — MHR body files built from Meta's release, guessed depth

- The MHR body is read at run time from `mhr_body.json.gz` in the `mhr` model folders (`folder_paths`, registered as
  `models/mhr` if no one else did; `extra_model_paths.yaml` can add more), else, for installs made before
  2026-12-04, from `ComfyUI_toyxyz_test_nodes/web/vendor/pose3d/mhr_female.json.gz` or
  `ComfyUI_RS_MultiCharacter_Sampler/web/pose3d/mhr-body.json.gz` (`ASSET_CANDIDATES`, first file found wins).
  The reader (`Rig`) expects the keys `names`, `parents` (parents before children), `localTransforms`
  (position, quaternion xyzw, scale), `vertices`, `faces`, `indices`/`weights` (4 influences per vertex),
  `shape.coefficients`, `proceduralRotations` and `openpose.landmarks` (nose/eye/ear vertex weights). If the format
  changes, `Rig` breaks loudly (KeyError) or, worse, a changed bind pose gives a body that looks wrong: check the
  rest render (`t1_rest.py`: skinning the rest pose must reproduce the stored vertices, error ~3e-7).
- `tools/make_mhr_assets.py` builds the files from `mhr-assets-v1-common.zip` (`rig.npz`) and
  `mhr-assets-v1-lod1.zip` (`lod1.npz`) of MHR v1.2.2 (sha256 checked against the release manifest, kept in the
  script): vertices = 0.01 x `base_shape` (the neutral body, coefficients 0), faces, skin indices/weights cut from 8
  to 4 columns (no vertex has more than 4 nonzero; the script stops if one does), local transforms = 0.01 x
  `joint_offsets` and `joint_prerotations`, identity basis = 0.01 x `shape_vectors[:45]`, twist rules from
  `parameter_transform` (each `_proc` row parameter is driven by exactly one non-`_proc` bone row). Meta's
  LICENSE.txt is copied byte for byte and a NOTICE.txt lists the changes. Nothing of it goes into this repository.
- Face points are this tool's own rules, not landmark data: eyes = the `l_eye`/`r_eye` joint cast forward onto the
  outermost head surface; nose = the front-most head vertex within 4 mm of the midline; ears = the auricle (the
  mesh-connected part of the head sticking out sideways past the widest cranium point more than 1 cm above the
  eyes, seeded at the most lateral vertex), the centre of its side-view extent, cast sideways onto the outermost
  surface. Don't tune them toward another tool's landmarks (the toyxyz file's are SAM 3D Body's, under the SAM
  License). Against those, eyes and nose are within 2.2 mm, ears 7–8 mm (5 mm higher, 4 mm further out and back).
- Check of the switch (2026-12-04, `output/mhr_meta_assets_20261204` and `output/mhr_assets_cmp_20261204`):
  `cmp_new.py` compares the built file with the toyxyz one: names, parents and faces equal; vertices (with the
  toyxyz body's 20 coefficients added), identity basis, local transforms, skin matrix and twist weights within
  4.1e-7 m / 1.8e-7. `t_assets.py` renders 4 OpenPose pictures (one with two people) on all body types from the
  toyxyz file, the new file, and the new file with the toyxyz face points swapped in: the last matches the first
  (at most 1 level apart except 0-2 single pixels on triangle edges per picture, float rounding of the vertices), so
  only the face points changed anything: 0.13–0.76% of pixels, all on the head,
  which is fitted 1.3–2.6° less nodded (yaw 0.4°, roll 0). `t_server.py` runs 3D Body → 3D Pose Editor through a
  server with the toyxyz and RS packs disabled: the server picture equals the direct render (SaveImage truncation)
  and the editor renders the 3D Body picture to the same bits.
- The look follows toyxyz's three.js editor by its settings only (hemisphere light #c9dcff/#253044 ×1.7, key light
  ×3.2 from (-2,4,3), GGX roughness .38, ACES, body #d6a85f, outline 4 px in the complementary color, FOV 36). That
  pack is GPL-3.0: no code was taken from it, and none may be. If toyxyz retrains the LLLite on a new look, these
  numbers in `render()` have to follow.
- The OpenPose decode matches exact keypoint colors (tolerance 12) of two palettes: controlnet_aux's and
  AlekPet's (keypoint i drawn in limb color i). Pictures resized with smoothing, JPEGs, or other editors' palettes
  lose joints; a missing joint keeps the body's rest pose for that limb. Tolerance 24 picked up AlekPet's
  overlapping lines near the neck.
- Depth is a guess: each bone's depth comes from how much shorter it is drawn than the body's bone; the sign is
  chosen by a forward-lean prior (torso) and by joint plausibility (limbs). Scale is the median of per-bone-type
  ratios; `proportion_tolerance` floors each type's scale. A max-ratio scale made AlekPet's default skeleton
  huge and leaning; keep the median.
- Checks (scripts in the 2026-12-04 test folder, `output/pose3d_openpose_20261204`):
  - `t3_lift.py`: 60 random synthetic poses → OpenPose picture → decode → lift → fit. Mean bone-direction error
    18.0° at tolerance 0.8 (17.3° at 0.9, 18.5° at 0.7), 8% of bones off by more than 45°; left flat it is 29.7°
    and 25%. A clearly higher number means the lift or fit broke.
  - `t4_alekpet.py`, `t5_multi.py`: AlekPet's default skeleton gives a standing body over the drawing; two
    people in one picture give two bodies in two colors.
  - `t9_gen.py` (Anima 2B int8 convrot, Spectrum, LLLite strength 1, seeds 101/102): the 3D body followed the
    pose in 6 of 6 pictures, the OpenPose picture fed directly in 2 of 6. Look at the pictures.
- Runs on the CPU (numpy), 1–2 s per picture.
- The rasterizer packs quantized inverse depth and the face id into one int64 per pixel (`_FID_BITS`, `_Z_SCALE`).
  Until 2026-12-04 the id had 17 bits (131,071 faces); a body plus its outline hull is about 55k faces, so from
  the 3rd person on ids wrapped into other bodies' faces: outlines vanished and the 4th/5th body was smeared with
  other faces' colors. Now 23 id bits (about 150 people) and 40 depth bits (steps of 2^-36 in 1/z, depths down to
  1/16 m); more faces than that raise an error. Check (`output/pose3d_fid_20261204`): `t_fid.py` renders 1–5
  people side by side in one color and compares with each person rendered alone, 0 differing pixels for every N
  (the 17-bit version: 0, 0, 17k, 53k, 98k); `t_same.py`: one or two people, all body types and close cameras
  (0.6 m) are bit-identical to the 17-bit version.
- Body types (`BODY_TYPES`, `get_body`) need two more things: `mhr_identity45.bin.gz` next to the
  mesh (MHR's 45 identity components, float32 little-endian, component-major 45 × vertices × 3, metres) and the
  mesh's `shape.coefficients`. A body is the mesh minus its own coefficients times the components plus the type's
  coefficients (components 0–19 shape the body; head 20–39 and hands 40–44 are left alone). Without either file
  part, a type keeps the mesh's shape with a warning and only its bone lengths change (the RS mesh has no
  coefficients). The coefficients of `female`, `male` and `child` are in MHR's own shape space, so they give the same
  body from the Meta-built file (coefficients 0) and from toyxyz's (its own 20); `mhr` is all zeros, the neutral
  body. If Meta ships another basis, the types change shape: rerun `check_basis.py` and look at `compare.png`.
- Bone lengths: `_scale_bones` gives each bone group a linear scale about the bone's head (limbs: length along the
  bone and thickness; torso: width/height/depth; head, hand, foot: uniform), moves child heads with their parent's
  scale, blends the vertices with the skin weights and drops the soles back to the floor. Bone rotations stay, so
  poses carry over. Skinning the rest pose of a scaled body reproduces its vertices (~2e-7 m).
- The `male` and `child` bone scales are fitted to Pose Editor's `BODIES` (`fitbones2.py`, bone lengths up to a
  common scale). If those presets change, refit and copy the numbers into `BODY_TYPES`; `recheck_presets.py` should
  show ~0% per-bone error for male and child. `female` keeps the female preset's bones except 12% narrower
  collarbones (neck-to-shoulder 11% shorter than drawn), which `proportion_tolerance` 0.8 absorbs: the preset still
  lifts straight (0°).
- Until 2026-12-04 there was a `female_mhr` type, toyxyz's shipped mesh (MHR plus 20 coefficients fitted by toyxyz);
  it went with the switch to Meta's files, as those coefficients are toyxyz's work. The type was never released.
- Body type scripts are in `output/pose3d_bodyshape_20261204` (2026-12-04): `table_*.png` (what each component does),
  `compare.png`, `child_poses2.png` (child in arms up, sitting, kneeling, squatting; squatting creases the same way
  on the adult body, a skinning limit), `gen.py` (Anima 2B int8 convrot, Spectrum, LLLite strength 1, seeds 101/102,
  same OpenPose on the old default body and the new type; `gen_sheet_*.jpg`): poses followed alike except a child with arms
  straight up, which became hands behind the head on the child body (0/2 against 2/2). Male gave broader shoulders
  and arms, child a bigger head and shorter legs; adult women changed little.
- `Poser` keeps every bone's pose a rotation: `rotate_world` conjugates with the inverse of the parent frame and
  projects the result to the nearest rotation (SVD). Until 2026-12-04 it used the transpose, which is the inverse only
  to the float32 precision of the asset's quaternions; over the spine iterations the poses drifted away from
  rotations (determinant down to 0.976) and limbs came out up to 1.7% short. Since the fix bone lengths hold to 1e-7;
  pictures differ from before by 2–4% of pixels, mask IoU 0.99 or more (`output/pose3d_link_20261204`,
  `fitcheck.py` saves renders and fit numbers, `beforeafter.py` compares, `before_after.jpg`).
- `fit()` ends by rounding each pose through a quaternion (`quat_pose(_mat_to_quat(...))`), the form a 3D Pose Editor
  value stores, so the `pose3d` output renders to the same bits in the editor node. The output: Poser's rotations
  and root offset, `procedural: false` per person (the twist bones stay as posed), the render camera (at the origin,
  looking along -Z; the target is put on that axis at the mean pelvis depth so the editor orbits about the bodies),
  the same camera as `home_camera`, and `floor_y` (the lowest ankle minus the rest ankle height) for the editor's
  grid. Check: `check_export.py` renders 4 OpenPose pictures and a 2-person one on all 4 body types through this node
  and through `pose3d_editor.render_state(pose3d)`: identical pixels and masks in all 20. If a person fails to lift
  (no neck or hips), it is left out of `pose3d`; the editor then colors the people after it one place earlier.

## 3D Pose Editor — three.js in a custom widget, the same rig on both sides

- Front end `web/pose3d_editor.js` uses the same public extension API as Pose Editor (`getCustomWidgets` for the
  input type `KLUDGE_POSE3D`, `node.addDOMWidget`, `nodeCreated`, `api.fetchApi`). The value is the JSON described in
  `pose3d_editor.py`'s docstring, saved as the fifth entry of `widgets_values`.
- three.js comes from `web/vendor/three/three.bundle.min.mjs` (r187 + OrbitControls + TransformControls; how to
  rebuild it is in that folder's README), imported only when a 3D Pose Editor node is made. Keep it `.mjs`: ComfyUI
  imports every `.js` under the web folder at startup. After updating three, rerun the checks below
  (TransformControls is no longer an Object3D since r169; the editor adds `getHelper()` to the scene).
- The browser gets the body from `GET /kludge/pose3d/mesh?body=...` (gzip JSON built from the `Rig` object the
  renderer uses: names, parents, local transforms, vertices, faces, skin indices/weights) and the list of bodies from
  `GET /kludge/pose3d/bodies`. Bodies come from `pose3d.get_body` / `pose3d.BODY_TYPES` when they exist, else the
  `mhr_female` / `mhr_male` files. An unknown body name falls back to the first type on both sides.
- Pose equivalence: JS sets `bone.quaternion = bindQ * pose`, Python `Rig.globals_` uses `local_r @ pose_r`, both skin
  with the 4 stored weights unnormalized. If `Rig` changes how it builds globals or skins (normalizes weights, applies
  scale differently), rerun `check_js.py`.
- Twist bones: the JS follows the MHR export's `proceduralRotations` (each twist bone turns about its local X by a
  weight times its source bone's twist, `2·atan2(q_x, q_w)`), read by `procedural_rotations()` from the asset the rig
  came from and dropped if that asset's bone names differ. The twist rotations are sent with the others; Python
  applies whatever it gets and does not recompute them. At the end of a wrist drag the twist about the forearm
  moves from `*_wrist` to `*_wrist_twist`, the bone the forearm twist bones follow.
- Camera: `pos`, `target`, vertical `fov`, up +Y, as in `pose3d.render`. `DEFAULT_CAMERA` exists in both files.
- `procedural: false` on a person turns off the twist-bone rule for that person in the JS (load, drags, mirror), so
  people from OpenPose to 3D Body keep the twist bones it posed (none) and the view matches its picture. Without the
  flag the editor would twist the arms' twist bones on load and the first run would differ from the input.
- `pose3d_in` (optional STRING, `forceInput`): the value's `follow_input` (missing = true) decides in Python
  (`follows_input`) whether a connected input is rendered, at the input's `width`/`height`. Whenever an input is
  connected the node returns it as the ui message `pose3d_in`; the JS `onExecuted` keeps it as the last input and, if
  still following, loads it into the view and sets `width`/`height`. `changed({ edit })` switches `follow_input` to
  false on any user edit while the input is linked (joints, move, camera orbit/pan/zoom end, fov, reset, mirror,
  body, add/delete, undo); `width`/`height`/`body_colors` changes and loading the input are not edits. Old saved
  workflows have no `pose3d_in` link and no flag and render their own value as before. If ComfyUI stops sending
  cached nodes' ui messages, a following editor still renders the input but its view updates only on a real run.
- Mirror assumes the rig is mirror-symmetric in X with `l_`/`r_` bone pairs (exact on MHR).
- Not checked: the Vue node mode, touch input, many 3D Pose Editor nodes at once (one WebGL context each; browsers
  allow about 16).
- Check (server with only this pack; the mesh came from the toyxyz folder on disk then, `models/mhr` since 2026-12-04). Scripts and pictures
  in `output/pose3d_editor_20261204`:
  - Browser: clicking a joint shows the rings and dragging a ring turns the limb; dragging empty space orbits; the
    wheel zooms the 3D view, not the graph. Pose, camera and bodies survive `serialize()` → `loadGraphData()`, and
    `graphToPrompt()` sends the same JSON. No console errors.
  - Run → Preview Image matches the editor view in pose and viewpoint (`editor_vs_output.png`), also with three
    body types in one scene (`editor_vs_output_bodies.png`).
  - `check_js.py`: 19 control bones turned at random plus a body offset; JS bone and vertex world positions equal
    Python's to 1.2e-5 m. Fitting the same pose from its 18 keypoints (`keypoints` path) puts joints within 1.0 cm
    on average (2.9 cm max) but loses hand, foot and twist orientation (mask IoU 0.63): it is only a fallback.
  - `check_payload.py`: the mesh JSON reproduces each body's `Rig` (rotations 1.3e-7, vertices 6e-8).
    Without `get_body` in `pose3d.py` the bodies are female/male and the render still works.
  - Mirror: mirrored bone positions equal the reflected originals (0.0 mm). Undo restores the pose.
  - `gen.py` (Anima 2B int8 convrot, Spectrum, LLLite strength 1, seeds 101/102), each pose through this node and
    through its `openpose` output → OpenPose to 3D Body: `sheet_reach.jpg`, `sheet_behind.jpg`,
    `sheet_leanback.jpg`, `sheet_stride34.jpg`. Look at the pictures. The control picture always shows the
    pose as set, but the LLLite follows depth only partly: an arm pointing at the camera came out 1 of 2 (0 of 2
    through OpenPose to 3D Body), hands behind the back 2 of 2 either way, a lean back 0 of 2 either way.
  Done 2026-12-04.
- Check of `pose3d_in` (2026-12-04, `output/pose3d_link_20261204`): `nodecheck.py` (following: the picture and
  mask equal OpenPose to 3D Body's, at the input's size; edited: the widget's pose; no input: the old tuple return).
  Browser, Pose Editor → OpenPose to 3D Body (male) → 3D Pose Editor → Preview Image: the first run loads the
  input's pose and camera into the view and the picture matches the view (`browser/run1_follow.png`, view left,
  picture right); turning the right shoulder switches to the orange "your edit" line and the next run renders the
  turned arm (`run2_edited.png`); Follow input shows the input again at once and the next run equals the first
  bit for bit; edited and following states survive `serialize()` → `loadGraphData()`, an edited pose still renders
  after reloading (`re_edited_reloaded.png`) and Follow input without a stored input switches back on the next run;
  an old-format workflow (no `pose3d_in`, 2 outputs on OpenPose to 3D Body) loads and renders its own pose
  (`old_workflow.png`); Reset view returns to the input's camera. No console errors from this pack.

## Bounding Box Editor — core's functions imported at run time, a custom widget in the frontend

- Why a node of its own: core Create Bounding Boxes' `editor_state` is a `BOUNDING_BOXES` widget the frontend draws
  only in the Vue node mode (Nodes 2.0); on the classic canvas it shows "Bounding Boxes: Node 2.0 only". The other
  way, a frontend extension drawing that widget for the core node on the classic canvas, was not taken: it would
  register a widget for a type the frontend itself owns (one more frontend update could draw both, or neither, or
  break the Vue editor), and it would have to follow the core node's `last_incoming` / upstream-priority logic and
  the frontend's private value handling. A separate node with its own widget type (`KLUDGE_BBOXES`) touches nothing
  of core's, and its value converts both ways (the `boxes` list is core's `editor_state` format).
- `bbox_editor.py` imports `comfy_extras.nodes_bounding_boxes` when the node runs (not at import, so a ComfyUI that
  moves it only breaks this node) and needs `boxes_from_input`, `boxes_to_regions`, `fractions_to_bbox_frame`,
  `build_elements`, `render_preview` and `_bg_from_image` (checked by name, missing ones listed in the error). It
  calls them as `CreateBoundingBoxes.execute` does with `editor_state`. If core changes that sequence (another
  rounding, palettes, a new field in the elements), follow it here; the comparison below shows the difference.
- The outputs are declared with the type names core uses: `IMAGE`, `BOUNDING_BOX`, `ARRAY` (`io.BoundingBox`,
  `io.Array`). If core renames them, the links to MOSS-Image Layout Prompt / SnapRef Moss Region stop connecting.
- Front end `web/bbox_editor.js` uses only the public extension API (`app.registerExtension`, `getCustomWidgets`,
  `node.addDOMWidget(..., {getValue, setValue, getMinHeight})`, `nodeCreated`, `node.onExecuted`, `api.apiURL`),
  like Pose Editor; the same risks apply (see that section). The backend accepts the custom type's value as is.
- Keys typed in the description / text fields stop at the field (`keydown` `stopPropagation`): without that the
  graph's shortcuts would see them, and Delete or Backspace removes the selected node.
- Resizing the canvas (`width` / `height`) rescales the stored pixels and rounds them; many size changes in a row
  can move an edge by a pixel. Undo restores the exact boxes. The Python side does the same rescale (as fractions)
  when the JSON's size differs from the widgets, for API prompts.
- The editor's box colors are its own (one hue per number); the preview output keeps core's (the first palette
  color, else grey). Palettes are kept in the JSON but not edited.
- Not checked: the Vue node mode (Nodes 2.0, off in this install; the DOM widget may show there too, untested),
  touch input, a `background` larger than the canvas ratio (drawn stretched in the editor, as core's preview does).
- Check (test server with this pack and snapref_moss only; `output/legacy_bbox_editor/` in the author's setup):
  - `compare_core.py`: the same boxes into this node, core Create Bounding Boxes as a JSON `bboxes` string, and core
    with them as `editor_state`; `bboxes` and `elements` (read with Preview Any) equal, previews pixel-identical.
    Cases: 1024² with two obj boxes and a text box, 832x1216 with odd pixel values and a full-canvas box, and the
    boxes drawn in the browser. All equal.
  - In the browser, classic canvas: three boxes drawn with the mouse, descriptions typed, box 03 set to `text` with
    a text; a box moved (clamped at the canvas edge), one resized by its corner handle; a fourth box drawn, Clear,
    Undo (all four back), row ✕ deletes one; Backspace / Delete in a field edit the field and leave the node alone;
    `width` 1024 -> 512 halves the x / width of every box, Undo puts width and boxes back. The value survives a page
    reload and opening the saved workflow file (`app.handleFile`), and `app.graphToPrompt()` sends it unchanged; a
    run from the UI shows the preview.
  - `moss_run.py`: the browser-drawn boxes (two `obj`, one `text`) -> MOSS-Image Layout Prompt (`character_boxes`
    "1, 2") and SnapRef Moss Region (`box_1` 1, `box_2` 2; Base int8 convrot, 1024², 28 steps, CFG 4, euler /
    simple, SLG 22): the image is bit-identical to the same graph with core Create Bounding Boxes fed the boxes as
    JSON, and follows the boxes (the girl in a red coat left, the boy with a scarf right, HELLO across the top).
  Done 2026-12-05.

## Releasing to the Comfy Registry

- Registry node id `kludge`, publisher `joykst96` (`pyproject.toml`). Neither can be changed after the
  first publish. The GitHub repository keeps the name `comfyui-kludge`; no code depends on the folder
  name the pack is installed under.
- A push to main that changes `pyproject.toml` runs `.github/workflows/publish_action.yml`, which
  publishes the `version` written in that file. It needs the repository secret `REGISTRY_ACCESS_TOKEN`
  (a publishing API key of the publisher, made on registry.comfy.org). Raise `version` for each release.
  Commits pushed without touching `pyproject.toml` reach only git clone installs.
- `requires-comfyui` is `>=0.45.0`: Guider Track Model and SnapRef were only checked there, and one
  failing import takes the whole pack down. Raise it when a node starts needing something newer.
- Check before pushing a release (comfy-cli, run in the repository):
  - `uvx --from comfy-cli comfy --skip-prompt node validate` checks the metadata and the registry's
    security rules (no `eval` / `exec`, no pip install at run time).
  - `uvx --from comfy-cli comfy --skip-prompt node pack` writes `node.zip` with what would be uploaded
    (git-tracked files). Look inside, then delete it: code, README, MAINTENANCE and the four license
    files, never weights.
  - 2026-11-21, version 0.1.0, comfy-cli through uvx: validate passed, 17 files in the archive.
  - 2026-11-24, version 0.1.2 (SnapRef style mode, mixed modes, and the fix for the reference being
    ignored after a compiled run, which 0.1.0 and 0.1.1 have): validate passed, 17 files.
  - 2026-11-30, version 0.1.3 (Anima NegPip, SnapRef six picture inputs): validate passed, 18 files
    (`negpip.py` added).
  - 2026-12-01, version 0.1.4 (SnapRef reference cache on the CPU between runs): validate passed, 18 files.
  - 2026-12-05, version 0.1.5 (Pose Editor, OpenPose to 3D Body, 3D Pose Editor, `tools/make_mhr_assets.py`):
    validate passed, 27 files (three.js bundle and its LICENSE included, no MHR data). validate now warns about
    several statements on one line (`;`, `if x: y`) and says it will become an error: keep one statement per line
    (`uvx ruff check --select E701,E702,E703 .`). The 35 such lines in `pose3d.py`/`pose3d_editor.py` were split
    before this release; 96 outputs (4 pictures x 4 bodies, 3D Body and 3D Pose Editor) hashed the same before and after.
