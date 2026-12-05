"""Export the text and image encoders to FP16 ONNX graphs for TensorRT.

TensorRT has no complex dtype, so the model's complex RoPE (torch.polar / view_as_complex) is
swapped for the same rotation written with real cos/sin. The script checks that the swap
leaves the PyTorch embeddings unchanged before it exports.
"""

import sys

import torch

from common import EMBED_DIM, IMAGE_SIZE, MAX_BATCH, MAX_TEXT_LEN, MODEL_DIR, ONNX_DIR, TEXTS, get_logger, require_cuda

log = get_logger("export")


def rms_norm(self, x):
    """The model's own fp32 RMSNorm fallback; the exporter has no rule for the fused aten op."""
    xf = x.float()
    return (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.eps)).type_as(x) * self.weight


def _inv_freq(dim: int, theta: float, device) -> torch.Tensor:
    return 1.0 / (theta ** (torch.arange(0, dim, 2, device=device, dtype=torch.float32) / dim))


def rope_1d(dim, end, theta, device):
    angles = torch.outer(torch.arange(end, device=device, dtype=torch.float32), _inv_freq(dim, theta, device))
    return torch.stack([angles.cos(), angles.sin()], dim=-1)  # (end, dim/2, 2)


def rope_2d(dim, height, width, theta, device):
    freqs = _inv_freq(dim, theta, device)
    fh = torch.outer(torch.arange(height, device=device, dtype=torch.float32), freqs[::2])
    fw = torch.outer(torch.arange(width, device=device, dtype=torch.float32), freqs[1::2])
    angles = torch.cat([fh[:, None, :].repeat(1, width, 1), fw[None, :, :].repeat(height, 1, 1)], dim=-1)
    return torch.stack([angles.cos(), angles.sin()], dim=-1).reshape(height * width, dim // 2, 2)


def apply_rope(x, cos_sin):
    """Same rotation as the model's complex multiply, on interleaved (real, imag) pairs."""
    xf = x.float().reshape(*x.shape[:-1], x.shape[-1] // 2, 2)
    cos = cos_sin[..., 0].view(1, x.shape[1], 1, x.shape[-1] // 2)
    sin = cos_sin[..., 1].view(1, x.shape[1], 1, x.shape[-1] // 2)
    x0, x1 = xf[..., 0], xf[..., 1]
    return torch.stack([x0 * cos - x1 * sin, x0 * sin + x1 * cos], dim=-1).flatten(3).type_as(x)


class TextEncoder(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, input_ids, attention_mask):
        return self.model.get_text_features(input_ids.long(), attention_mask.long())


class ImageEncoder(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, pixel_values):
        return self.model.get_image_features(pixel_values.half())


def main() -> int:
    require_cuda()
    from transformers import AutoModel, AutoTokenizer

    model = AutoModel.from_pretrained(MODEL_DIR, trust_remote_code=True, dtype=torch.float16).cuda().eval()
    tok = AutoTokenizer.from_pretrained(MODEL_DIR, trust_remote_code=True)
    batch = tok(TEXTS[:8], padding=True, return_tensors="pt").to("cuda")
    ids, mask = batch.input_ids.int(), batch.attention_mask.int()
    pixels = torch.randn(2, 3, IMAGE_SIZE, IMAGE_SIZE, device="cuda")
    text, image = TextEncoder(model), ImageEncoder(model)

    with torch.inference_mode():
        ref = text(ids, mask), image(pixels)
        mod = sys.modules[type(model).__module__]
        mod.precompute_freqs_cis_1d, mod.precompute_freqs_cis_2d, mod.apply_rotary_emb = rope_1d, rope_2d, apply_rope
        mod.RMSNorm.forward = rms_norm
        mod.torch._assert_async = lambda *a, **k: None  # the EOS check; Triton's tokenizer always appends EOS
        new = text(ids, mask), image(pixels)
    for name, a, b in zip(("text", "image"), ref, new):
        cos = torch.nn.functional.cosine_similarity(a, b).min().item()
        log.info("real-valued RoPE vs complex RoPE, %s: min cosine %.6f", name, cos)
        if not cos >= 0.9999:  # also fails NaN
            sys.exit(f"ERROR: the real-valued RoPE changed the {name} embeddings (min cosine {cos:.6f})")
        if a.shape[-1] != EMBED_DIM:
            sys.exit(f"ERROR: {name} embedding width {a.shape[-1]} != {EMBED_DIM}")

    ONNX_DIR.mkdir(parents=True, exist_ok=True)
    b = torch.export.Dim("batch", min=1, max=MAX_BATCH)
    s = torch.export.Dim("seq", min=2, max=MAX_TEXT_LEN)
    jobs = [
        ("text", text, (ids, mask), ["input_ids", "attention_mask"], "text_embeds",
         {"input_ids": {0: b, 1: s}, "attention_mask": {0: b, 1: s}}),
        ("image", image, (pixels,), ["pixel_values"], "image_embeds", {"pixel_values": {0: b}}),
    ]
    for name, module, args, inputs, output, shapes in jobs:
        path = ONNX_DIR / f"{name}.onnx"
        log.info("exporting %s -> %s", name, path)
        program = torch.onnx.export(module, args, input_names=inputs, output_names=[output],
                                    dynamic_shapes=shapes, dynamo=True, opset_version=20)
        program.save(str(path), external_data=True)
        log.info("saved %s", path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
