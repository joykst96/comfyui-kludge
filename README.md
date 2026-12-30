# comfyui-kludge

Makeshift ComfyUI helper nodes, added as needs come up. Category `kludge`. Nodes named Anima are for
Anima (2B / 2.9B) only. Formerly `comfyui-anima-kludge`; node IDs are unchanged. Tooltips and node descriptions
are in English and Korean (ComfyUI's language setting picks one).

What to check after an update: [MAINTENANCE.md](https://github.com/joykst96/comfyui-kludge/blob/main/MAINTENANCE.md). Measurements and test records: [NOTES.md](https://github.com/joykst96/comfyui-kludge/blob/main/NOTES.md).

## Install

Needs ComfyUI 0.45.0 or newer and no extra Python packages.

- Comfy Registry: `comfy node install kludge`, or
- `git clone https://github.com/joykst96/comfyui-kludge` inside `ComfyUI/custom_nodes`.

OpenPose to 3D Body and 3D Pose Editor also need the MHR body (Meta, Apache-2.0, not included). Download
`mhr-assets-v1-common.zip` and `mhr-assets-v1-lod1.zip` (24 MB) from
https://github.com/facebookresearch/MHR/releases/tag/v1.2.2 into `ComfyUI/models/mhr`, then run from the
ComfyUI_windows_portable folder (or with any Python that has numpy):

```
python_embeded\python.exe ComfyUI\custom_nodes\comfyui-kludge\tools\make_mhr_assets.py ComfyUI\models\mhr
```

It checks the zips and writes the body files next to them; the zips can be deleted afterwards.

## Anima model chain

```
Load Diffusion Model → Anima INT8 Quantize → LoRA loader(s) → Anima 2.9B LoRA Remap
  → Anima SPEED → Spectrum → Anima Block Compile → Anima SnapRef → Anima SnapRef Region → Anima NegPip → KSampler
```

Every node is optional; keep the order.

**Anima INT8 Quantize** (`KludgeAnimaInt8Quantize`) — quantizes a bf16 Anima model to int8 while loading,
nothing written to disk. `convrot` (default) or `rowwise`. Same result as a pre-quantized `int8_tensorwise` file.

**Anima 2.9B LoRA Remap** (`KludgeAnima29BLoraRemap`) — makes 2B Anima LoRAs work on Anima 2.9B. Put it after
the LoRA loaders; LoRAs already made for 2.9B are left alone. It also makes 2B Anima LLLite (core Apply Anima
LLLite) work on 2.9B, wherever Apply Anima LLLite sits in the chain; without it the LLLite lands on the wrong blocks
and the control is mostly ignored.

**Spectrum** (`KludgeAnimaSpectrum`) — on most steps the transformer blocks are skipped and their output is
predicted from earlier steps. Keeps the normal KSampler; at 30 steps, 17 full calls and 13 predicted. Also
for MOSS-Image (about 35% faster) and MiniMax H3 (about 30% faster). Use er_sde, euler, euler_ancestral,
dpmpp_2m, uni_pc or heun; it stays off for the SDE multistep samplers. Uses VRAM (+0.5 GB at 1024² on Anima,
+1–2.2 GB on 2–5 s H3 videos): lower `history_size` or set `history_dtype` int8 to cut it. Few-step turbo models gain
nothing.

**Anima SPEED** (`KludgeAnimaSPEED`) — runs the early steps on a half-size latent, then expands it. Pays off
together with Spectrum at large sizes (1536²); at 1024² Spectrum alone is faster. Pose and camera tags can get
lost. Acts on full-denoise sampling only.

**Anima Block Compile** (`KludgeAnimaBlockCompile`) — `torch.compile` per transformer block, also with
`--use-ck-attention`. Turns off dynamic VRAM for the model. The first run after a start or a resolution change
compiles.

**Anima SnapRef** (`KludgeAnimaSnapRef`) — character or style reference with
[SnapRef](https://github.com/ArcAnima/SnapRef) weights; write only the scene in the prompt. Same result as the
SnapRef node, but fast on int8 and works with Block Compile (2B int8: 7.0 s against 12.9–15.5 s). Weights in
`models/loras`: `snapref_v3.safetensors` (every mode and two characters), or the older `snapref_v2s_pre1`
(`mode` style) and `snapref_v2a`. Put it after Block Compile.
- `mode`: Character & Style, Character (character only), Style (art style only; describe the character).
  Workflows saved with the older names cs / char / style still run and open with the new names.
- `image_2` … `image_6`: more views of the character or more references, with `weight_n` and `mode_n`. With
  different characters, describe each one in the prompt or they blend into one design. A Character picture with
  a Style picture (`mode_2` Style) works like the SnapRef node's Mix.
- `two_characters` (needs `snapref_v3` or later): `image` and `image_2` are two different characters and stay
  apart without boxes. Write a people tag (`2girls`) and the scene. With one picture, the prompt describes the
  other character. Two at most, outfits can still move between them, and who stands left is not set (for that,
  use Anima SnapRef Region). A Style picture next to them (`mode_3` Style) is not counted.
- Works on the same model as [Anima Role Ref KV](https://huggingface.co/AnticPan/Anima-Role-Ref-KV) (in either
  order): SnapRef for the character, Role Ref KV with only a `pose_image` for the pose.
- `strength` below 0 or `fidelity` below 1 lets the prompt change the outfit.
- About 0.9 GB per 1 MP picture (0.6 GB for a Style picture next to a character); from five pictures on lower
  `ref_megapixels`.

**Anima SnapRef Region** (`KludgeAnimaSnapRefRegion`) — one box per Anima SnapRef picture, so two characters don't
blend: each picture is read only inside its box, and outside every box only the pictures left at 0. Draw the boxes with Bounding
Box Editor (or Create Bounding Boxes) and connect `bboxes`; `width` / `height` as on the box node and the latent.
`box_1` … `box_6` give the box of each SnapRef picture input; they start at 0 (the whole image, as without this
node), so set the ones that go in a box and leave a Style picture at 0. The prompt stays as usual (scene only). Keep `grow` at 0 when boxes touch. About +0.3 s per image.

**Anima NegPip** (`KludgeAnimaNegPip`) — a negative prompt that works at CFG 1 (Turbo LoRA): the negative is
appended to the positive with negative weights, and `(tag:-1)` written in the positive works the same. Takes
model, positive and negative and passes them on; put it right before the sampler. `enabled` off is the same as
no node. At CFG above 1 it costs about 27% more time.

## MOSS-Image

**SnapRef Moss and SnapRef Moss Region below are deprecated.** Use the SnapRef Moss node of
[ArcAnima/SnapRef](https://github.com/ArcAnima/SnapRef): with its v4 adapter it also keeps several characters apart
(turn on Separate characters and give each person a sentence in the prompt). These two stay for saved workflows and
read `snapref_moss_v1_pre1` only; they refuse v4.

**SnapRef Moss** (`KludgeSnapRefMoss`) — character reference with the
[SnapRef Moss](https://github.com/ArcAnima/SnapRef) adapter (`snapref_moss_v1_pre1` in `models/snapref_moss`); the
SnapRef Moss pack itself is not needed. One to four pictures of one character; write only the scene in the prompt.
`fidelity` below 1 lets the prompt change the outfit. A picture is read whole unless a mask is connected (Load
Image's mask output for a transparent background); background removal is not built in.
- `attention`: model reads the pictures with the attention function of the model's own blocks, which is Comfy
  Kitchen's int8 attention for an int8 model file (Base int8, 11.4 s without a reference: one picture 13.0 → 12.5 s
  against the SnapRef Moss node, two pictures at `fidelity` 0.75 19.3 → 15.3 s). pytorch gives that node's picture,
  bit for bit.

**SnapRef Moss Region** (`KludgeSnapRefMossRegion`) — the same with one character per layout box, so two characters
don't blend. Give each picture the number of its box (`box_1` … `box_4`); `width` / `height` as on the box node.
Keep `grow` and `feather` at 0 when boxes touch. Two boxes add 2.4 s to an 11.4 s image, three at 1536×1024
2.6 s to 20.1 s.
```
Load Diffusion Model → SnapRef Moss Region → SkipLayerGuidanceDiTSimple → KSampler
Create Bounding Boxes ─ bboxes ─┘   └ elements → MOSS-Image Layout Prompt → positive
```

![Two references with swapped colors in touching boxes: SnapRef Moss gives the same girl twice, SnapRef Moss Region keeps each in her box](docs/snapref_moss_region.webp)

**Bounding Box Editor** (`KludgeBoundingBoxEditor`) — Create Bounding Boxes with a box editor that also works on
the classic canvas (core's shows "Node 2.0 only" there). Drag to draw, move and resize; the list below sets each
box's type, description and text; the selected box's fields open to the whole text, wrapped, and double-clicking
a box types in its description. The canvas shows each description wrapped inside its box. Same outputs as the core node. Box 01 is drawn first (back); ▲ / ▼ change the
number. The canvas has the shape of `width` / `height`; when those are linked, the editor reads a Resolution Selector,
Int or primitive node right away and any other node after a run. Give the same width / height to the latent, Layout
Prompt and SnapRef Moss Region, or the boxes come out stretched.

## 3D pose LLLite

Control pictures for toyxyz's Anima 3D pose LLLite (`anima_3dpose_outline_7000`).
```
Pose Editor → OpenPose to 3D Body → (3D Pose Editor) → LLLite
```

![An OpenPose picture of a seated pose, the 3D body made from it, and the Anima picture drawn with the LLLite](docs/pose3d_chain.webp)

**Pose Editor** (`KludgePoseEditor`) — draw an OpenPose picture by dragging the joints of a skeleton in the node.
Drag a bone (or Shift+drag) to move a person, double-click a joint to leave it out. Drag a box over empty space
to pick several joints (Shift adds more, even from other people), then drag any picked one to move them together. Body presets Female, Male and
Child; pick the same `body_type` in OpenPose to 3D Body. Keep people apart: + Person finds free space and turns
the status line red when there is none. `width` / `height` can come from another node (Resolution Selector, an
Int): the editor takes that size at once and refits the pose.

**OpenPose to 3D Body** (`KludgeOpenPoseTo3DBody`) — turns an OpenPose picture into a render of a posed 3D body in
the look the LLLite was trained on. Depth is guessed from how much shorter each bone is drawn
(`proportion_tolerance`). `body_type`: female (default), mhr, male, child. Connect `pose3d` to 3D Pose Editor to fix
what the guess got wrong. CPU, 1–2 s per picture.

**3D Pose Editor** (`KludgePose3DEditor`) — pose the 3D body directly: click a joint and turn it with the rings,
orbit, pan and zoom the camera. Outputs `image`, `mask` and an `openpose` picture. With `pose3d_in` connected it
follows the input until you edit; Load input runs just the nodes feeding `pose3d_in` and shows their pose at once,
no output needs to be connected. `width` / `height` can come from another node, as in Pose Editor (while it
follows `pose3d_in`, the input's own size is used). The LLLite follows depth only partly.

## Other

**Guider Track Model** (`KludgeGuiderTrackModel`) — put it between a guider (`BasicGuider`, `CFGGuider`) and
SamplerCustomAdvanced when the model is larger than VRAM: without it re-runs can get 2–3x slower after a video
VAE decode. Output unchanged. Not needed with KSampler.

**VAE Low Memory** (`KludgeVAELowMemory`) — put it after Load VAE to cut the memory peak of the normal VAE Encode and
VAE Decode at high resolution, at the same speed (2048²: encode 3.9 → 0.7 GB, decode 5.0 → 0.8 GB; 3072²: 8.7 → 1.2,
11.3 → 1.4 GB). The picture is processed in horizontal bands with exact overlaps, so unlike the Tiled nodes there are
no seams; differences are rounding. For the Qwen Image / Wan 2.1 VAE (Anima, Krea 2), still images; video is
unchanged. `band_height`: lower uses less memory up to about 2048², above that 256 is already the floor.

## License

MIT, Copyright (c) 2026 joykst96 (LICENSE). Code only; no model weights or body data are included.
Parts follow other projects' code, whose licenses are kept:

- `block_compile.py`: AnimaBlockCompile from anima_lora by Seunghyun Ji (MIT, LICENSE-anima-lora).
- `spectrum.py`, `speed.py`: ComfyUI-Spectrum-KSampler by sorryhyun (MIT, LICENSE-spectrum-ksampler);
  the spectral expansion in `speed.py` follows anima_lora's `spd_core` (LICENSE-anima-lora).
- `snapref.py`, `snapref_moss.py`: parts follow SnapRef by ArcAnima (Apache License 2.0, LICENSE-snapref);
  each file's header lists what was taken and changed.
- `web/vendor/three/three.bundle.mjs`: the parts of three.js r187 the 3D Pose Editor uses, with OrbitControls and
  TransformControls (MIT, `web/vendor/three/LICENSE`). Its `bind` and `connect` method calls are written in property
  form (same meaning); `web/vendor/three/README.md` says why and how it is built.

Everything else is this pack's own code. NegPip and the pose editors were written from the idea only, without
reading other implementations. `pose3d.py` and `tools/make_mhr_assets.py` contain no mesh data: the tool builds the
MHR body from Meta's release into the models folder, with Meta's license and a notice of the changes. SnapRef
weights are a derivative of the CircleStone Model (CircleStone Labs Non-Commercial License).

## Thanks

- [comfyui-anima-blockcompile](https://github.com/sorryhyun/anima_lora/tree/main/custom_nodes/comfyui-anima-blockcompile)
  and [anima_lora](https://github.com/sorryhyun/anima_lora) by Seunghyun Ji: Block Compile, the SPD expansion.
- [ComfyUI-Spectrum-KSampler](https://github.com/sorryhyun/ComfyUI-Spectrum-KSampler) by sorryhyun: Spectrum and
  SPEED. Papers: Spectrum (Han et al., CVPR 2026, arXiv:2603.01623), SPD (Xiao et al., arXiv:2605.18736).
- [SnapRef](https://github.com/ArcAnima/SnapRef) by ArcAnima: the reference adapters, weights and nodes.
- [ComfyUI_toyxyz_test_nodes](https://github.com/toyxyz/ComfyUI_toyxyz_test_nodes) and
  [Anima_ControlNet-LLLite](https://huggingface.co/toyxyz/Anima_ControlNet-LLLite) by toyxyz: the 3D pose LLLite
  and the look of its renders (no code taken).
- [open-pose-editor](https://github.com/ZhUyU1997/open-pose-editor) by ZhUyU1997: the idea of 3D Pose Editor (no
  code or models used).
- [MHR](https://github.com/facebookresearch/MHR) by Meta: the body, skeleton and body shapes.
- [three.js](https://threejs.org): the 3D view of 3D Pose Editor.
- [NegPiP](https://github.com/hako-mikan/sd-webui-negpip) by hako-mikan and
  [cd-tuner_negpip-ComfyUI](https://github.com/laksjdjf/cd-tuner_negpip-ComfyUI) by laksjdjf: the idea behind NegPip
  (no code read or used).
- [ComfyUI_RS_Fast_VAE](https://github.com/raspie10032/ComfyUI_RS_Fast_VAE) by raspie10032: the prompt to lower this
  VAE's memory peak in VAE Low Memory (code read, none used; it fuses the layers into GPU kernels, this pack runs
  them in bands).
- [ComfyUI-EasyUseAnima](https://github.com/n0va39/ComfyUI-EasyUseAnima) by n0va39: confirmed the 2B → 2.9B block
  table; showed Spectrum and SPEED in practice.
- [comfy-model-tools](https://github.com/Comfy-Org/comfy-model-tools) by Comfy-Org: the int8 ConvRot quantizer
  INT8 Quantize was checked against.
- [ComfyUI-INT8-Fast](https://github.com/BobJohnson24/ComfyUI-INT8-Fast) by BobJohnson24: LoRAs on int8 models.
- [ComfyUI-Lora-Manager](https://github.com/willmiao/ComfyUI-Lora-Manager) by willmiao: the LoRA loader used in
  testing.
- [ComfyUI](https://github.com/comfyanonymous/ComfyUI) and Comfy Kitchen: compile wrapper, LoRA patching, int8
  attention.
