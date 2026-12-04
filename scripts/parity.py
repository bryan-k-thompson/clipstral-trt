"""Parity and retrieval: Triton (FP16 TensorRT) and PyTorch bf16 against a PyTorch fp32 reference.

Passes only if the Triton embeddings reach the cosine thresholds in common.py for both modalities
and the Triton image->caption top-1 matches the fp32 reference for every image. Writes
results/parity.json; the Triton benchmark and the report refuse to run unless "passed" is true.
"""

import io
import sys

import numpy as np
import torch
from PIL import Image

from common import (IMAGE_SIZE, MODEL_DIR, PARITY_MEAN_COS, PARITY_MIN_COS, RESULTS, TEXTS, get_logger,
                    image_paths, parity_failures, require_cuda, write_json)

log = get_logger("parity")

# image index -> caption, written by looking at each picture
RETRIEVAL = {
    0: "a red windmill above a cabaret on a street",
    1: "a gothic cathedral lit up at night",
    2: "a white lemur clinging to a tree",
    4: "bread and a cake baking in an oven",
    5: "a brick city hall tower by the water",
    7: "small boats moored in a harbour at dusk",
    11: "a green copper statue holding a torch",
    15: "a toucan perched on a wooden branch",
}


def cosines(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    a = a / np.linalg.norm(a, axis=1, keepdims=True)
    b = b / np.linalg.norm(b, axis=1, keepdims=True)
    return (a * b).sum(axis=1)


def top1(img: np.ndarray, txt: np.ndarray) -> list[int]:
    return (img @ txt.T).argmax(axis=1).tolist()


def main() -> int:
    require_cuda()
    import triton_io
    from transformers import AutoImageProcessor, AutoModel, AutoTokenizer

    client = triton_io.connect()
    paths = image_paths()
    blobs = [p.read_bytes() for p in paths]
    captions = list(RETRIEVAL.values())
    tok = AutoTokenizer.from_pretrained(MODEL_DIR, trust_remote_code=True)
    proc = AutoImageProcessor.from_pretrained(MODEL_DIR, trust_remote_code=True, transform="squash",
                                              size=IMAGE_SIZE, use_cv2_resize=True)
    px = proc([Image.open(io.BytesIO(b)).convert("RGB") for b in blobs], return_tensors="pt")["pixel_values"]
    model = AutoModel.from_pretrained(MODEL_DIR, trust_remote_code=True, dtype=torch.float32).cuda().eval()

    def run_torch(dtype):
        with torch.inference_mode():
            out = {}
            for key, texts in (("text", TEXTS), ("captions", captions)):
                t = tok(texts, padding=True, return_tensors="pt").to("cuda")
                out[key] = model.get_text_features(t.input_ids, t.attention_mask).float().cpu().numpy()
            out["image"] = model.get_image_features(px.to("cuda", dtype)).float().cpu().numpy()
        return out

    emb = {"fp32": run_torch(torch.float32)}
    model.to(torch.bfloat16)
    emb["bf16"] = run_torch(torch.bfloat16)
    del model
    torch.cuda.empty_cache()
    emb["triton"] = {"text": triton_io.embed_texts(client, TEXTS), "captions": triton_io.embed_texts(client, captions),
                     "image": triton_io.embed_images(client, blobs)}

    report = {"thresholds": {"min_cos": PARITY_MIN_COS, "mean_cos": PARITY_MEAN_COS}, "cosine_vs_fp32": {},
              "retrieval": {}}
    for variant in ("bf16", "triton"):
        for modality in ("text", "image"):
            c = cosines(emb[variant][modality], emb["fp32"][modality])
            row = {"min": round(float(c.min()), 5), "mean": round(float(c.mean()), 5), "n": len(c)}
            report["cosine_vs_fp32"][f"{variant}_{modality}"] = row
            log.info("%s %s vs fp32: %s", variant, modality, row)

    idx = list(RETRIEVAL)
    truth = list(range(len(idx)))
    picks = {v: top1(emb[v]["image"][idx], emb[v]["captions"]) for v in ("fp32", "bf16", "triton")}
    for v, p in picks.items():
        report["retrieval"][v] = {"top1": p, "accuracy": sum(a == b for a, b in zip(p, truth)) / len(truth)}
        log.info("retrieval %s: top-1 %s, accuracy %.3f", v, p, report["retrieval"][v]["accuracy"])
    report["retrieval"]["triton_matches_fp32"] = picks["triton"] == picks["fp32"]
    failures = parity_failures(report["cosine_vs_fp32"], report["retrieval"]["triton_matches_fp32"])
    for f in failures:
        log.error("parity: %s", f)
    report["failures"] = failures
    ok = not failures

    report["passed"] = ok
    write_json(RESULTS / "parity.json", report)
    if not ok:
        sys.stderr.write("PARITY FAILED: see results/parity.json\n")
        return 1
    log.info("parity passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
