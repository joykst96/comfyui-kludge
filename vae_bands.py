"""VAE Low Memory.

Encodes and decodes one image with a Wan 2.1 layout VAE (Qwen Image VAE: Anima, Krea 2) in horizontal bands.

The memory goes to the layers at half and full resolution, and everything outside the middle block is local: 3x3
convolutions, nearest x2 upsampling, x2 downsampling with a 3x3 convolution, SiLU, and an RMS norm over the channels
of a single pixel. The only attention runs at 1/8 size. So a band of output rows depends on a known, small range of
input rows. Each band is computed from exactly that range and the rows a cut edge has reached are dropped after
every layer. Nothing is blended and no layer sees a different neighbourhood than in the full pass, unlike tiled
encoding and decoding, which also cut the attention. What remains is rounding: a convolution kernel may sum in
another order for another input size.

Video (more than one frame) goes through the VAE's own encode and decode.
"""
from functools import partial

import comfy.model_management
from comfy.ldm.wan.vae import CausalConv3d, Resample, ResidualBlock, WanVAE

# Layers that run on the whole picture next to the middle block, because banding them saves next to nothing and
# recomputes more overlap. Decoder: three residual blocks at 1/8 size and the first upsampling.
_DECODER_WHOLE = 4
# Encoder: bands end after the third downsampling, two residual blocks at 1/8 size are left.
_ENCODER_BANDED = 9


def _resized(layer, rows):
    if isinstance(layer, Resample):
        return rows * 2 if layer.mode.startswith("upsample") else rows // 2
    return rows


def _needed(layer, top, bottom, height):
    """Input rows [top, bottom) that these output rows of the layer depend on. height: rows of the input."""
    if isinstance(layer, ResidualBlock):  # two 3x3 convolutions
        top, bottom = top - 2, bottom + 2
    elif isinstance(layer, Resample):
        if layer.mode.startswith("upsample"):  # nearest x2, then a 3x3 convolution
            top, bottom = (top - 1) // 2, bottom // 2 + 1
        else:  # one zero row below, then a 3x3 convolution with stride 2: row n reads 2n .. 2n + 2
            top, bottom = top * 2, bottom * 2 + 1
    elif isinstance(layer, CausalConv3d):
        top, bottom = top - 1, bottom + 1
    return max(top, 0), min(bottom, height)


def _run_bands(layers, x, rows):
    """The layers applied to x, `rows` output rows at a time."""
    heights = [x.shape[-2]]
    for layer in layers:
        heights.append(_resized(layer, heights[-1]))

    out = None
    for start in range(0, heights[-1], rows):
        spans = [(start, min(start + rows, heights[-1]))]
        for layer, height in zip(reversed(layers), reversed(heights[:-1])):
            spans.append(_needed(layer, *spans[-1], height))
        spans.reverse()
        first, last = spans[0]
        y = x[..., first:last, :]
        for layer, (top, bottom) in zip(layers, spans[1:]):
            y = layer(y)
            first = _resized(layer, first)
            y = y[..., top - first:bottom - first, :]
            first = top
        if out is None:
            out = y.new_empty((*y.shape[:-2], heights[-1], y.shape[-1]))
        out[..., start:start + rows, :] = y
        del y
    return out


def _decode(model, rows, z, **kwargs):
    if z.shape[2] != 1 or kwargs:
        return type(model).decode(model, z, **kwargs)
    decoder = model.decoder
    x = decoder.conv1(model.conv2(z))
    for layer in (*decoder.middle, *decoder.upsamples[:_DECODER_WHOLE]):
        x = layer(x)
    return _run_bands([*decoder.upsamples[_DECODER_WHOLE:], *decoder.head], x, rows)


def _encode(model, rows, x, **kwargs):
    if x.shape[2] != 1 or kwargs:
        return type(model).encode(model, x, **kwargs)
    encoder = model.encoder
    x = _run_bands([encoder.conv1, *encoder.downsamples[:_ENCODER_BANDED]], x, rows // 8)
    for layer in (*encoder.downsamples[_ENCODER_BANDED:], *encoder.middle, *encoder.head):
        x = layer(x)
    return model.conv1(x).chunk(2, dim=1)[0]


def _memory_used(original, rows, scale, shape, dtype):
    """Estimate for ComfyUI (what to unload first, how many of a batch at once): about twice the measured peak.
    scale: image pixels per row of the input."""
    if shape[2] != 1:
        return original(shape, dtype)
    height, width = shape[-2] * scale, shape[-1] * scale
    return (90 * height + 900 * min(rows + 32, height)) * width * comfy.model_management.dtype_size(dtype)


class KludgeVAELowMemory:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "vae": ("VAE",),
            "band_height": ("INT", {"default": 256, "min": 64, "max": 4096, "step": 64,
                                    "tooltip": "Image rows encoded or decoded at a time. Lower uses less memory and "
                                               "recomputes more overlap."}),
        }}

    RETURN_TYPES = ("VAE",)
    FUNCTION = "patch"
    CATEGORY = "kludge"
    DESCRIPTION = ("Lowers the memory peak of VAE Encode and VAE Decode at high resolution by working in horizontal "
                   "bands with exact overlaps, so there are no seams and the result is the same up to rounding. For "
                   "the Qwen Image / Wan 2.1 VAE (Anima, Krea 2), still images. Place after Load VAE and use the "
                   "normal VAE Encode / VAE Decode, not the Tiled ones. Video is unchanged.")

    def patch(self, vae, band_height):
        model = vae.first_stage_model
        if type(model) is not WanVAE or model.attn_scales:
            raise ValueError("VAE Low Memory works with the Qwen Image / Wan 2.1 VAE only, "
                             f"got {type(model).__module__}.{type(model).__name__}.")
        vae = vae.clone()
        vae.patcher.add_object_patch("encode", partial(_encode, model, band_height))
        vae.patcher.add_object_patch("decode", partial(_decode, model, band_height))
        vae.memory_used_encode = partial(_memory_used, vae.memory_used_encode, band_height, 1)
        vae.memory_used_decode = partial(_memory_used, vae.memory_used_decode, band_height, 8)
        return (vae,)
