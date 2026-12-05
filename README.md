# comfyui-kludge

Makeshift ComfyUI helper nodes, added as needs come up. Category `kludge`.
Most are for Anima (2B / 2.9B): the nodes named Anima are Anima only. Spectrum also works on
MOSS-Image and MiniMax H3, SnapRef Moss Region is for MOSS-Image only, and Guider Track Model works
with any model. Pose Editor, OpenPose to 3D Body and 3D Pose Editor make control pictures for toyxyz's
Anima 3D pose LLLite. Bounding Box Editor draws layout boxes (core Create Bounding Boxes' outputs) on the
classic canvas.

This repository was named `comfyui-anima-kludge` before; node IDs are unchanged.

```
Load Diffusion Model → Anima INT8 Quantize → LoRA loader(s) → Anima 2.9B LoRA Remap
  → Anima SPEED → Spectrum → Anima Block Compile → Anima SnapRef → Anima NegPip → KSampler
```

Every node is optional; keep the order.

## Install

Needs ComfyUI 0.45.0 or newer and no extra Python packages. Either

- from the Comfy Registry, where the pack is named `kludge`: `comfy node install kludge`, or
- `git clone https://github.com/joykst96/comfyui-kludge` inside `ComfyUI/custom_nodes`.

OpenPose to 3D Body and 3D Pose Editor also need the MHR body (Meta, Apache-2.0), which is not included. Download
`mhr-assets-v1-common.zip` and `mhr-assets-v1-lod1.zip` (24 MB) from
https://github.com/facebookresearch/MHR/releases/tag/v1.2.2 into `ComfyUI/models/mhr`, then run, from the
ComfyUI_windows_portable folder (or with any Python that has numpy):

```
python_embeded\python.exe ComfyUI\custom_nodes\comfyui-kludge\tools\make_mhr_assets.py ComfyUI\models\mhr
```

It checks the zips' sha256 and writes `mhr_body.json.gz`, `mhr_identity45.bin.gz`, Meta's `LICENSE.txt` and a
`NOTICE.txt` into that folder; the zips can be deleted afterwards. Without these files, the mesh of an installed
ComfyUI_toyxyz_test_nodes or ComfyUI_RS_MultiCharacter_Sampler is used if there is one.

## Nodes

**Anima INT8 Quantize** (`KludgeAnimaInt8Quantize`) — quantizes a bf16 Anima model to int8 while
loading, nothing written to disk. `convrot` (default, lower error) or `rowwise` (no rotation).
Same result as a pre-quantized `int8_tensorwise` file. Put it right after Load Diffusion Model.

**Anima 2.9B LoRA Remap** (`KludgeAnima29BLoraRemap`) — lets 2B Anima LoRAs work on Anima 2.9B by
moving their patches onto the 2.9B blocks they came from. Put it after the LoRA loaders (LoRA
Manager, core LoRA loader, ...). LoRAs already made for 2.9B and 2B models are left alone.

**Spectrum** (`KludgeAnimaSpectrum`) — Spectrum feature forecasting: on most steps the
transformer blocks are skipped and their output is predicted from earlier steps. A model patch, so the
normal KSampler stays; the step count is read from the sampler, so there is no steps input to keep in
sync. Defaults match ComfyUI-Spectrum-KSampler (30 steps: 17 full model calls, 13 predicted).
Use er_sde, euler, euler_ancestral, dpmpp_2m, uni_pc or heun; it switches itself off for the
dpmpp_2m/3m SDE samplers, which get color blotches with Spectrum. Keeps the full-call features in
VRAM: about +0.5 GB at 1024² and +1.2 GB at 1536² (batch 1; `history_size` 8 halves it).
`history_dtype` int8 stores all but the newest two features as int8 (per-channel scale): about half
that memory, at the same speed, with no visible change (composition, hands and text stay). It matters
most on MiniMax H3 (1344x768 5 s: sampler peak 5.7 → 4.0 GB, 2.9 GB together with `history_size` 6);
Anima saves about 0.2 GB at 1024² and 0.5 GB at 1536², MOSS-Image 0.25 GB at 1024². Default bf16.
Plain Spectrum only: the original's mod guidance, SEA scheduling and CFG corrections are not included.
Also takes MOSS-Image models (SFT, Base, with the edit and control LoRAs): 25 steps run 15 full
steps and 10 predicted, about 35% faster with the same composition and text. A small text block can
still break on some seeds; `warmup_steps` 10 fixed the case found (about 22% faster instead).
Also takes MiniMax H3 video+audio models (tested on text-to-video): the template's 20 steps run 14
full steps and 6 predicted, about 30% faster with the same video and nearly the same audio. The
features are large there (about +1 GB for 2 s and +2.2 GB for 5 s at 864x480), so lower
`history_size` for big or long videos. Few-step turbo models gain nothing (no step is predicted).

**Anima SPEED** (`KludgeAnimaSPEED`) — SPD multi-resolution sampling: the early steps run on a
half-size latent, which is then spectrally expanded to full size at sigma 0.7. Unlike the original
SPEED sampler (Euler only) it wraps whichever sampler the KSampler uses. Changes the composition:
content tags hold, pose and camera tags (lying, from above, drawing bow) can get lost. With
Spectrum on the same model it is the full SPEED; it pays off at large sizes (1536²), at 1024²
Spectrum alone is faster. Only acts on full-denoise sampling: a hires pass or img2img on the same
model runs normally. Anima only: on MOSS-Image it runs but garbles rendered text, and it does not
handle MiniMax H3's packed video+audio latent.

**Anima Block Compile** (`KludgeAnimaBlockCompile`) — `torch.compile` per transformer block, also
with Comfy Kitchen attention (`--use-ck-attention`). Turns off dynamic VRAM for the model and uses a
little more attention memory. The first run after a server start or resolution change compiles.

**Anima SnapRef** (`KludgeAnimaSnapRef`) — character reference with
[SnapRef](https://github.com/ArcAnima/SnapRef) weights: give it a picture of a character and write
only the scene in the prompt. It computes what the SnapRef node computes, but patches the model in a
way that keeps int8 models fast and works with Anima Block Compile. Measured on Anima 2B int8 convrot,
1024², 30 steps, one reference: 7.0 s with Block Compile (6.2 s without a reference) and 8.0 s without
compile (7.2–7.9 s); the SnapRef node takes 12.9–15.5 s there and fails with Block Compile. Put the
weights (`snapref_v2a.safetensors`, or `snapref_v2s_pre1.safetensors` for style mode) in `models/loras`;
the SnapRef node itself is not needed. Put this
node after Anima Block Compile: in front of it, every change of the reference or its settings rebuilds
and recompiles the model. `mode` cs takes character and art style from the picture, char the character
only. `mode` style (v2s weights) takes only the art style: write the character and the scene in the
prompt, and give one or more pictures in the style you want; it costs the same time as cs.
Experimental: `mode_2` … `mode_6` read `image_2` … `image_6` in another mode than `image`, for example a
character picture in char and a style picture in style, with a scene-only prompt. The SnapRef weights
were not trained for that; in a small test the character held and the art style followed three of
four style pictures clearly, while outfit details and skin tone drifted more than with one mode.
With two or three character pictures of different characters, describe each one in the prompt in a
sentence (hair, eyes, outfit): with a scene-only prompt they blend into one design. Small items
(glasses, eye color) still wander between the characters. Several pictures of one style add up in
strength (three at weight 0.35 look like one at weight 1); beyond one or two the faces and skin tones
of the style pictures start to show.
`strength` below 0 or `fidelity` below 1 lets the prompt change the outfit; `image_2` … `image_6`
add views of the same character (a full-body view fixes the lower body), with `weight_1..6` for how much
each counts and `mode_2..6` for mixed modes. The encoded reference takes about 0.9 GB per 1 MP
picture: in VRAM while sampling, in system RAM between runs. From five pictures on lower
`ref_megapixels` (six pictures at 1 MP still fill a 16 GB card: 10.7 s per image with the same pictures,
17 s when they change for every image; at 0.5 MP 8.0 s).
The first time the node runs in a session it drops torch's compiled code once, so blocks compiled
before it are compiled again (otherwise they would ignore the reference).
Works on Anima 2.9B (blocks are mapped) and with other LoRAs, 2.9B LoRA Remap and Spectrum. Not
included from the SnapRef node: `ref_guidance`, `use_batch` and the picture-picker node. The weights
are a derivative of Anima (CircleStone non-commercial license) and are not part of this repository.

**SnapRef Moss Region** (`KludgeSnapRefMossRegion`) — MOSS-Image only: one character reference per
layout box. Needs the [SnapRef Moss](https://github.com/ArcAnima/SnapRef) node pack and its adapter
(`models/snapref_moss`); this node uses that pack's code for the adapter and the pictures and adds only
the read. Draw the boxes with Create Bounding Boxes (or Bounding Box Editor), mark them in MOSS-Image Layout Prompt's
`character_boxes`, connect its `bboxes` output here, and give each picture the number of its box
(`box_1` … `box_4`, as in the box preview); `width` / `height` are the ones on Create Bounding Boxes.
```
Load Diffusion Model → SnapRef Moss Region → SkipLayerGuidanceDiTSimple → KSampler
Create Bounding Boxes ─ bboxes ─┘   └ elements → MOSS-Image Layout Prompt → positive
```
SnapRef Moss reads all its pictures through one softmax, so two characters blend into one (or the one
picture goes onto every person in the image). Here each picture is read on its own and only inside its
box; nothing is read outside the boxes. In a test with two or three characters whose colors were
swapped (hair, eyes, ribbons, skirt), hair and eye colors stayed with their box in 12 of 12 images,
where SnapRef Moss gave one character twice or swapped colors in nearly every image. What can still
mix: small items where boxes overlap (hugging), and small items of small far-apart figures (the model's
own attention copies them; a mask on the read cannot stop that). Keep `grow` and `feather` at 0 when
boxes touch: widening them let the neighbour's hair clip in on 3 of 3 seeds. `weight_n` scales one
picture inside its box (it drops fast: at 0.5 only the hair color of the character was left); `strength`, `fidelity` and `background` work as on SnapRef Moss. Takes the
place of a SnapRef Moss node on the same model. About +3% sampling time and the same reference memory
as SnapRef Moss with the same pictures. With one picture and a box over the whole canvas it is
bit-identical to SnapRef Moss.

**Bounding Box Editor** (`KludgeBoundingBoxEditor`) — draw layout boxes inside the node, also on the classic
canvas, where core Create Bounding Boxes shows only "Node 2.0 only" (its box widget exists in the Vue node mode
alone). Drag on empty space to draw a box, drag a box to move it, drag one of the eight handles of the selected box
to resize it; the list under the canvas gives each box its type (`obj` or `text`), description and, for text
boxes, the text to render, and deletes it. Undo / Redo, Delete, Clear, and ▲ Earlier / ▼ Later to change a box's
number: box 01 is drawn first (background) and the last one is in front, and these numbers are the ones
MOSS-Image Layout Prompt's `character_boxes` and SnapRef Moss Region's `box_n` use. The outputs `preview`,
`bboxes` and `elements` are made by core Create Bounding Boxes' own functions, so they have its format and go where
its outputs go; given the same boxes (as core's JSON `bboxes` input or its `editor_state`) both nodes give equal
`bboxes` and `elements` and the same preview, pixel for pixel. `width` and `height` set the canvas; changing them
keeps the boxes where they are as fractions of it. The optional `background` is drawn behind the boxes in the
preview, and in the editor after a run. The boxes are kept as JSON in the node's `boxes` value
(`{"width", "height", "boxes": [...]}`, the list being core's `editor_state` format), so they are saved with the
workflow, and a prompt sent through the API may give that JSON, a bare core box list or core elements. Color
palettes are not edited here (kept if the JSON has them). No libraries.

**Anima NegPip** (`KludgeAnimaNegPip`) — a negative prompt that works at CFG 1 (Turbo LoRA), where the
sampler ignores the negative. It sits between the model/positive/negative and the KSampler (MODEL,
positive and negative in; the same three out) and appends the negative prompt to the positive with
negative weights: `blurry` counts as `(blurry:-1)`, `(blurry:1.3)` as `-1.3`, times `strength`. Negative
weights written straight into the positive, like `(simple background:-1)`, work the same way. Without
this node ComfyUI multiplies the whole text embedding by -1, which breaks the picture (washed-out colors,
wrong hair and clothes, smudges); with it the attention keys keep the tag as usual and only the values
are flipped. `enabled` off passes all three inputs through untouched (bit-identical to not having the
node); it is an input socket, so an outside switch can turn it off, e.g. for CFG above 1. `strength` 0 is
not the same as off. `negative_out` sends the negative on as is (`keep`) or zeroed out (`zero_out`); it
only matters at CFG above 1, where the negative now acts twice and cond and uncond are run as two
batches (about +27% time at CFG 4.5). Put it after Anima Block Compile, right before the sampler: it
re-runs whenever a prompt changes, and in front of Block Compile that would recompile every time.
With Block Compile the first switch between prompts with and without negative weights recompiles once
(2–4 s); after that, about +0.08 s per image on 2B and none measurable on 2.9B (Turbo, 8 steps, 1024²).
A prompt without negative weights and an empty negative give the same image, bit for bit, as without the
node. Anima 2B and 2.9B. The idea is NegPiP by hako-mikan; the first ComfyUI version is by laksjdjf.
This node was written from scratch from the idea, without reading their code.

**Guider Track Model** (`KludgeGuiderTrackModel`) — for workflows that sample through a guider
(`BasicGuider` or `CFGGuider` → `SamplerCustomAdvanced`) with a model larger than VRAM. Without it,
re-running the workflow with a new seed can get 2-3x slower per step from the second run, typically
after a video VAE decode: ComfyUI no longer counts the cached guider's model as part of the running
prompt, drops its pinned RAM first, and re-reads the offloaded part of the model file every step.
Put it between the guider node and SamplerCustomAdvanced's `guider` input. Output is unchanged
(bit-identical latents). Measured on MiniMax H3 (20 GB model, 16 GB VRAM, 40 GB RAM), three runs in
a row with decode: 1.30 / 2.94 / 3.73 s per step without it, 1.30 / 1.30 / 1.30 with it. Not needed
with KSampler, whose model input is tracked directly.

**Pose Editor** (`KludgePoseEditor`) — make an OpenPose picture by dragging the joints of a COCO-18 skeleton
inside the node. Drag a joint to move it, drag a bone (or Shift+drag) to move the whole person, double-click a
joint to leave it out; buttons add, remove and scale people, undo and redo, and load a background picture to trace
over (uploaded to `input/kludge_pose/`, shown only in the editor). New people and Reset use the chosen body preset:
Female (the default; the proportions of OpenPose to 3D Body's default `female` body, so it lifts to a straight,
front-facing body), Male (wider shoulders, longer arms) or Child (about five heads tall); pick the same `body_type` in OpenPose
to 3D Body. + Person puts the new person in free space, apart from everyone already there (standing on the
same floor if there is room, smaller if not); existing people never move. When even a small person does not
fit, it goes where it overlaps least and the status line turns red: move, scale down or remove someone, since
OpenPose to 3D Body mixes up the joints of people that overlap. `width` and `height` set the picture size; changing
them scales the pose to fit. The pose is kept as JSON in the node's `pose` value, so it is saved with the workflow,
and the picture is drawn in Python from that JSON (controlnet_aux colors on black, unantialiased joints), so a
prompt sent through the API gives the same picture. No libraries: plain canvas in the browser, numpy on the server.

**OpenPose to 3D Body** (`KludgeOpenPoseTo3DBody`) — turns an OpenPose picture into a render of a posed
3D body in the style toyxyz's `anima_3dpose_outline_7000` LLLite was trained on (shaded body on black,
thick outline in the complementary color), so a 2D pose can drive that LLLite. The joints are read from
the picture's colors (the standard controlnet_aux palette, which Pose Editor draws, and AlekPet's PoseNode
palette, chosen automatically), each bone gets a depth from how much shorter it is than the body's bone, and the body is
posed to match and rendered from a camera that puts every joint back on its pixel. Several people get
the colors in `body_colors`, one per person. `proportion_tolerance` (0.5–1.0) is how much shorter
than the body a drawn bone may be before it is treated as pointing toward or away from the camera;
lower keeps more of a badly proportioned drawing flat. `body_type` picks the body: `female` (the default: slim,
flat belly, narrow waist and shoulders), `mhr` (MHR's neutral body, all shape coefficients 0), `male` (broad
shoulders) or `child` (about five heads tall). The shapes are MHR's
own body-shape components and the male and child skeletons have their own bone lengths, which also set how depth
is read: draw a child with the Child preset and pick `child`, or the pose comes out as a small, tilted adult. The
Pose Editor presets of the same name lift to a straight body. On Anima 2B (LLLite strength 1, 2 seeds) the
pictures follow the body: broader shoulders and thicker arms with `male`, a big head and short legs with `child`;
clothed adult women change little between `female` and the broader, rounder body it replaced as the default. A child with straight arms overhead came out
with hands behind the head on the child body (0 of 2, 2 of 2 on the adult body). Leaning toward the camera is the guess when the
picture cannot tell (a 2D pose does not say which way a bone points in depth); hands and fingers stay
at rest. Runs on the CPU, 1–2 s per picture. Needs the MHR body files in `models/mhr` (see Install).
On synthetic poses the bone directions came out 18° off on average (30° if the pose is left flat), and
with the LLLite at strength 1 on Anima 2B, 6 of 6 pictures followed the pose against 2 of 6 with the
OpenPose picture fed directly. The `pose3d` output is the fitted scene (bone rotations, body, camera) as a 3D Pose
Editor value: connect it to that node's `pose3d_in` to fix in 3D what the 2D picture got wrong (an arm that should
point away, not toward the camera) and render from there. The 3D Pose Editor renders this value to the same pixels
as this node. For a batch of pictures it carries the first one's.

**3D Pose Editor** (`KludgePose3DEditor`) — pose the 3D body itself, in the node, and render it for toyxyz's Anima
3D pose LLLite. Nothing is guessed from a 2D picture: whether an arm points toward or away from the camera, a lean
back and the camera angle are set by hand. The view shows the body the server renders (same rig, same mesh; the
body types come from `pose3d.py`): click a joint (pelvis, spine, neck, head, collarbones, shoulders, elbows, wrists,
hips, knees, ankles) and drag the rings to turn it, or switch to Move to shift the whole person; drag empty space to
orbit, right-drag to pan, the wheel zooms. The body menu sets the selected person's body and the body of new people;
buttons undo, reset the pose, mirror it left/right, reset the camera, add and delete people and open the editor large.
The view keeps the `width` × `height` aspect and shows exactly the output frame; `fov` is the vertical field of
view. Bone rotations, body offsets and the camera are kept as JSON in the node's `pose3d` value (saved with the
workflow; an API prompt renders the same picture), and the server draws the `image` with the lights and outline of
OpenPose to 3D Body, plus the body `mask` and an `openpose` picture of the projected joints. A person given in the
JSON only as 3D joint positions (`keypoints`) is fitted to the body instead. Fingers stay at rest.
The optional `pose3d_in` input takes a pose to start from, such as OpenPose to 3D Body's `pose3d`. While the editor
follows the input (a green line above the view says so) each run renders the input at its own picture size, the
picture OpenPose to 3D Body made, and loads it into the view, with `width` and `height` set to the input's size and
Reset view going to the input's camera. Turning a joint, moving a person or the camera, or any other edit switches
to your own pose (an orange line): later runs render the editor's pose and ignore the input, and the workflow saves
which of the two it is. The Follow input button goes back: the view shows the last input at once (after a run in
this session; otherwise from the next run). People from OpenPose to 3D Body keep their twist bones as that node
posed them, so the view and the picture match it exactly. Uses three.js
in the browser (bundled in `web/vendor/three`) and needs the MHR body files, like OpenPose to 3D Body. The control picture always shows the pose as set,
but the LLLite follows depth only partly: on Anima 2B at strength 1 (2 seeds each) an arm pointing at the camera
came out 1 of 2 (0 of 2 through OpenPose to 3D Body), hands behind the back 2 of 2 either way, a lean back 0 of 2
either way.

Update risks and checks for each node: [MAINTENANCE.md](MAINTENANCE.md).

## License

MIT, Copyright (c) 2026 joykst96 (see LICENSE), except the parts of `snapref.py` and
`snapref_moss_region.py` derived from SnapRef, which are under the Apache License 2.0 (see LICENSE-snapref).
Code only; no model weights are included.
Parts follow other projects' code, whose licenses and notices are kept:

- `block_compile.py`: AnimaBlockCompile from anima_lora by Seunghyun Ji (MIT, LICENSE-anima-lora).
- `spectrum.py`, `speed.py`: ComfyUI-Spectrum-KSampler by sorryhyun (MIT, LICENSE-spectrum-ksampler);
  the spectral expansion in `speed.py` follows anima_lora's `spd_core` (LICENSE-anima-lora).
- `negpip.py`: this pack's own code (MIT); only the idea comes from NegPiP (see Thanks), no code was
  taken from any NegPip implementation.
- `pose_editor.py`, `web/pose_editor.js`: this pack's own code (MIT), written from scratch without reading other
  pose editors' code.
- `pose3d.py`, `tools/make_mhr_assets.py`: this pack's own code (MIT). They contain no mesh data; the MHR body and its
  body-shape components (Meta, Apache-2.0) are built from Meta's release by the tool into the models folder, with
  Meta's license and a notice of the changes, and read from there at run time. The face points (nose, eyes, ears)
  are set by geometric rules on the mesh in the tool.
- `pose3d_editor.py`, `web/pose3d_editor.js`: this pack's own code (MIT), written from scratch. The idea of a browser
  3D pose editor comes from open-pose-editor (see Thanks); none of its code or models were used.
  `web/vendor/three/three.bundle.min.mjs` is three.js r187 with its OrbitControls and TransformControls (MIT,
  `web/vendor/three/LICENSE`), bundled unchanged.
- `snapref.py`: the weight file loading, reference encoding and reference image handling follow the
  ComfyUI node of SnapRef by ArcAnima (Apache License 2.0, LICENSE-snapref). The file's header lists
  what was taken and what was changed. The SnapRef adapter weights are licensed separately: they are a
  derivative of the CircleStone Model, under the CircleStone Labs Non-Commercial License.
- `snapref_moss_region.py`: the per-box read follows the read in SnapRef Moss (ArcAnima's SnapRef repository,
  `comfyui_nodes/snapref_moss`, Apache License 2.0, LICENSE-snapref); the file's header lists what was taken and what
  was changed. Everything else (adapter, pictures, encoding) is that pack's code, imported at run time, not copied.

## Thanks

These projects were referenced while making this pack. Thank you to their authors.

- [comfyui-anima-blockcompile](https://github.com/sorryhyun/anima_lora/tree/main/custom_nodes/comfyui-anima-blockcompile)
  by Seunghyun Ji: the per-block compile node this pack's Block Compile is built on.
- [ComfyUI-Spectrum-KSampler](https://github.com/sorryhyun/ComfyUI-Spectrum-KSampler) by sorryhyun:
  the Spectrum and SPEED samplers that the Spectrum and SPEED nodes follow and were checked against.
  Papers: Spectrum (Han et al., CVPR 2026, arXiv:2603.01623), SPD (Xiao et al., arXiv:2605.18736).
- [anima_lora](https://github.com/sorryhyun/anima_lora) by Seunghyun Ji: the SPD spectral expansion
  (`networks/spd_core.py`) and the method notes behind Spectrum and SPEED on Anima.
- [SnapRef](https://github.com/ArcAnima/SnapRef) by ArcAnima: the reference adapter, its weights and
  the node that the SnapRef node here follows and was checked against, setting by setting.
- [ComfyUI_toyxyz_test_nodes](https://github.com/toyxyz/ComfyUI_toyxyz_test_nodes) and
  [Anima_ControlNet-LLLite](https://huggingface.co/toyxyz/Anima_ControlNet-LLLite) by toyxyz: the 3D
  pose LLLite and the look of its training renders, which OpenPose to 3D Body matches (colors, lights,
  outline). No code was taken from the editor.
- [open-pose-editor](https://github.com/ZhUyU1997/open-pose-editor) by ZhUyU1997: the browser 3D pose editor
  for ControlNet that 3D Pose Editor takes its idea from (click a joint, turn it with rings, orbit the camera).
  Its code and models were not used.
- [three.js](https://threejs.org) by the three.js authors: the 3D view of 3D Pose Editor.
- [MHR](https://github.com/facebookresearch/MHR) (Momentum Human Rig) by Meta: the body, skeleton and body-shape
  space of OpenPose to 3D Body and 3D Pose Editor (Apache-2.0, downloaded by the user, see Install).
- [NegPiP](https://github.com/hako-mikan/sd-webui-negpip) by hako-mikan: the idea behind the NegPip
  node (negative weights on the attention values only). Its code was not read or used.
- [cd-tuner_negpip-ComfyUI](https://github.com/laksjdjf/cd-tuner_negpip-ComfyUI) by laksjdjf: the first
  NegPip for ComfyUI. Its code was not read or used either.
- [ComfyUI-EasyUseAnima](https://github.com/n0va39/ComfyUI-EasyUseAnima) by n0va39: its 2.9B LoRA
  support uses the same 2B → 2.9B block table, which helped confirm the mapping. Its AiO sampler
  showed how Spectrum and SPEED are used in practice.
- [comfy-model-tools](https://github.com/Comfy-Org/comfy-model-tools) by Comfy-Org: the int8 ConvRot
  quantizer whose output the INT8 Quantize node was checked against.
- [ComfyUI-INT8-Fast](https://github.com/BobJohnson24/ComfyUI-INT8-Fast) by BobJohnson24: referenced
  for how LoRAs can be handled on int8 models.
- [ComfyUI-Lora-Manager](https://github.com/willmiao/ComfyUI-Lora-Manager) by willmiao: the LoRA loader
  this pack was tested with.
- [ComfyUI](https://github.com/comfyanonymous/ComfyUI) and Comfy Kitchen: the compile wrapper,
  LoRA patching and int8 attention this pack relies on.
