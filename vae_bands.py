"""VAE Low Memory Decode.

Decodes one image with a Wan 2.1 layout VAE (Qwen Image VAE: Anima, Krea 2) in horizontal bands.

The decoder's memory goes to its last two sizes (half and full resolution), and everything after the middle block
is local there: 3x3 convolutions, nearest x2 upsampling, SiLU, and an RMS norm over the channels of a single pixel.
The only attention runs at 1/8 size. So a band of output rows depends on a known, small range of input rows.
Each band is computed from exactly that range and the rows a cut edge has reached are dropped after every layer.
Nothing is blended and no layer sees a different neighbourhood than in the full decode, unlike tiled decoding,
which also cuts the attention. What remains is rounding: a convolution kernel may sum in another order for
another input size.

Video latents (more than one frame) go through the VAE's own decode.
"""
from functools import partial

import comfy.model_management
from comfy.ldm.wan.vae import CausalConv3d, Resample, ResidualBlock, WanVAE

# `upsamples` layers that run on the whole picture: three residual blocks at 1/8 size and the first upsampling.
# Banding them too saves next to nothing and recomputes more overlap.
_WHOLE = 4


def _needed(layer, top, bottom, height):
    """Input rows [top, bottom) that these output rows of the layer depend on. height: rows of the input."""
    if isinstance(layer, ResidualBlock):  # two 3x3 convolutions
        top, bottom = top - 2, bottom + 2
    elif isinstance(layer, Resample):  # nearest x2, then a 3x3 convolution
        top, bottom = (top - 1) // 2, bottom // 2 + 1
    elif isinstance(layer, CausalConv3d):
        top, bottom = top - 1, bottom + 1
    return max(top, 0), min(bottom, height)


def _decode(model, rows, z, **kwargs):
    if z.shape[2] != 1 or kwargs:
        return type(model).decode(model, z, **kwargs)
    decoder = model.decoder
    x = decoder.conv1(model.conv2(z))
    for layer in (*decoder.middle, *decoder.upsamples[:_WHOLE]):
        x = layer(x)

    layers = [*decoder.upsamples[_WHOLE:], *decoder.head]
    scales = [2 if isinstance(layer, Resample) else 1 for layer in layers]
    heights = [x.shape[-2]]
    for scale in scales:
        heights.append(heights[-1] * scale)

    out = None
    for start in range(0, heights[-1], rows):
        spans = [(start, min(start + rows, heights[-1]))]
        for layer, height in zip(reversed(layers), reversed(heights[:-1])):
            spans.append(_needed(layer, *spans[-1], height))
        spans.reverse()
        first, last = spans[0]
        y = x[..., first:last, :]
        for layer, scale, (top, bottom) in zip(layers, scales, spans[1:]):
            y = layer(y)
            first *= scale
            y = y[..., top - first:bottom - first, :]
            first = top
        if out is None:
            out = y.new_empty((*y.shape[:-2], heights[-1], y.shape[-1]))
        out[..., start:start + rows, :] = y
        del y
    return out


def _memory_used(original, rows, shape, dtype):
    """Estimate for ComfyUI (what to unload first, how many of a batch at once): about twice the measured peak."""
    if shape[2] != 1:
        return original(shape, dtype)
    height, width = shape[-2] * 8, shape[-1] * 8
    return (90 * height + 900 * min(rows + 32, height)) * width * comfy.model_management.dtype_size(dtype)


class KludgeVAEBandedDecode:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "vae": ("VAE",),
            "band_height": ("INT", {"default": 256, "min": 64, "max": 4096, "step": 64,
                                    "tooltip": "Image rows decoded at a time. Lower uses less memory and recomputes "
                                               "more overlap."}),
        }}

    RETURN_TYPES = ("VAE",)
    FUNCTION = "patch"
    CATEGORY = "kludge"
    DESCRIPTION = ("Lowers the memory peak of VAE Decode at high resolution by decoding in horizontal bands with exact "
                   "overlaps, so there are no seams and the picture is the same up to rounding. For the Qwen Image / "
                   "Wan 2.1 VAE (Anima, Krea 2), still images. Place between Load VAE and VAE Decode (the normal one, "
                   "not Tiled). Encoding and video are unchanged.")

    def patch(self, vae, band_height):
        model = vae.first_stage_model
        if type(model) is not WanVAE or model.attn_scales:
            raise ValueError("VAE Low Memory Decode works with the Qwen Image / Wan 2.1 VAE only, "
                             f"got {type(model).__module__}.{type(model).__name__}.")
        vae = vae.clone()
        vae.patcher.add_object_patch("decode", partial(_decode, model, band_height))
        vae.memory_used_decode = partial(_memory_used, vae.memory_used_decode, band_height)
        return (vae,)
