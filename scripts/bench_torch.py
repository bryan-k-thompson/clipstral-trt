"""PyTorch baseline: bf16 eager transformers on CUDA, the way the model card runs it.

Times each modality at batch 1/8/32, twice: encoder only (inputs already on the GPU) and
end to end (raw text or JPEG bytes in, embeddings on the host out). Writes results/raw/torch.json.
"""

import io
import sys

import torch
from PIL import Image

from common import (BATCHES, IMAGE_SIZE, MODEL_DIR, RESULTS, TEXTS, VramSampler, get_logger, image_paths,
                    encoder_text_len, repeat_to, require_cuda, summarize, time_calls, write_json)

log = get_logger("bench_torch")


def main() -> int:
    text_len = encoder_text_len()
    require_cuda()
    from transformers import AutoImageProcessor, AutoModel, AutoTokenizer

    with VramSampler() as vram:
        model = AutoModel.from_pretrained(MODEL_DIR, trust_remote_code=True, dtype=torch.bfloat16).cuda().eval()
        tok = AutoTokenizer.from_pretrained(MODEL_DIR, trust_remote_code=True)
        proc = AutoImageProcessor.from_pretrained(MODEL_DIR, trust_remote_code=True, transform="squash",
                                                  size=IMAGE_SIZE, use_cv2_resize=True)
        jpegs = [p.read_bytes() for p in image_paths()]
        sync = torch.cuda.synchronize
        out = {"text": {"encoder": [], "e2e": []}, "image": {"encoder": [], "e2e": []}}

        def embed_texts(texts):
            t = tok(texts, padding=True, return_tensors="pt").to("cuda")
            return model.get_text_features(t.input_ids, t.attention_mask)

        def embed_jpegs(blobs):
            imgs = [Image.open(io.BytesIO(b)).convert("RGB") for b in blobs]
            px = proc(imgs, return_tensors="pt")["pixel_values"].to("cuda", torch.bfloat16)
            return model.get_image_features(px)

        with torch.inference_mode():
            for n in BATCHES:
                texts, blobs = repeat_to(TEXTS, n), repeat_to(jpegs, n)
                # encoder timing at the same fixed shape as the trtexec runs (end to end pads to the longest)
                t = tok(texts, padding="max_length", max_length=text_len, return_tensors="pt").to("cuda")
                imgs = [Image.open(io.BytesIO(b)).convert("RGB") for b in blobs]
                px = proc(imgs, return_tensors="pt")["pixel_values"].to("cuda", torch.bfloat16)
                torch.cuda.reset_peak_memory_stats()
                runs = {
                    ("text", "encoder"): lambda: model.get_text_features(t.input_ids, t.attention_mask),
                    ("text", "e2e"): lambda: embed_texts(texts).cpu(),
                    ("image", "encoder"): lambda: model.get_image_features(px),
                    ("image", "e2e"): lambda: embed_jpegs(blobs).cpu(),
                }
                for (modality, kind), fn in runs.items():
                    row = summarize(time_calls(fn, sync=sync), n)
                    if (modality, kind) == ("text", "encoder"):
                        row["seq_len"] = t.input_ids.shape[1]
                    out[modality][kind].append(row)
                    log.info("%s %s %s", modality, kind, row)
                log.info("batch %d torch peak allocated %.0f MiB", n, torch.cuda.max_memory_allocated() / 2**20)
    out["vram_mib"] = vram.delta_mib
    out["torch_peak_allocated_mib"] = round(torch.cuda.max_memory_allocated() / 2**20)
    out["versions"] = {"torch": torch.__version__, "cuda": torch.version.cuda, "gpu": torch.cuda.get_device_name(0)}
    log.info("VRAM above idle (nvidia-smi peak): %d MiB", vram.delta_mib)
    write_json(RESULTS / "raw" / "torch.json", out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
