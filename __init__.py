from .block_compile import KludgeAnimaBlockCompile
from .guider_track import KludgeGuiderTrackModel
from .int8_quantize import KludgeAnimaInt8Quantize
from .lora_remap import KludgeAnima29BLoraRemap
from .negpip import KludgeAnimaNegPip
from .pose3d import KludgeOpenPoseTo3DBody
from .pose3d_editor import KludgePose3DEditor
from .pose_editor import KludgePoseEditor
from .snapref import KludgeAnimaSnapRef
from .snapref_moss_region import KludgeSnapRefMossRegion
from .spectrum import KludgeAnimaSpectrum
from .speed import KludgeAnimaSPEED

NODE_CLASS_MAPPINGS = {
    "KludgeAnimaInt8Quantize": KludgeAnimaInt8Quantize,
    "KludgeAnima29BLoraRemap": KludgeAnima29BLoraRemap,
    "KludgeAnimaSpectrum": KludgeAnimaSpectrum,
    "KludgeAnimaSPEED": KludgeAnimaSPEED,
    "KludgeAnimaBlockCompile": KludgeAnimaBlockCompile,
    "KludgeGuiderTrackModel": KludgeGuiderTrackModel,
    "KludgeAnimaSnapRef": KludgeAnimaSnapRef,
    "KludgeSnapRefMossRegion": KludgeSnapRefMossRegion,
    "KludgeAnimaNegPip": KludgeAnimaNegPip,
    "KludgeOpenPoseTo3DBody": KludgeOpenPoseTo3DBody,
    "KludgePoseEditor": KludgePoseEditor,
    "KludgePose3DEditor": KludgePose3DEditor,
}
NODE_DISPLAY_NAME_MAPPINGS = {
    "KludgeAnimaInt8Quantize": "Anima INT8 Quantize (kludge)",
    "KludgeAnima29BLoraRemap": "Anima 2.9B LoRA Remap (kludge)",
    "KludgeAnimaSpectrum": "Spectrum (kludge)",
    "KludgeAnimaSPEED": "Anima SPEED (kludge)",
    "KludgeAnimaBlockCompile": "Anima Block Compile (kludge)",
    "KludgeGuiderTrackModel": "Guider Track Model (kludge)",
    "KludgeAnimaSnapRef": "Anima SnapRef (kludge)",
    "KludgeSnapRefMossRegion": "SnapRef Moss Region (kludge)",
    "KludgeAnimaNegPip": "Anima NegPip (kludge)",
    "KludgeOpenPoseTo3DBody": "OpenPose to 3D Body (kludge)",
    "KludgePoseEditor": "Pose Editor (kludge)",
    "KludgePose3DEditor": "3D Pose Editor (kludge)",
}

# Front ends of Pose Editor (web/pose_editor.js) and 3D Pose Editor (web/pose3d_editor.js, three.js in web/vendor).
WEB_DIRECTORY = "./web"
