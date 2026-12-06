"""Parity and retrieval checks for Triton embeddings.

With no arguments this retains the original cycle 1 comparison. Cycle 2 splits
reference generation from checking so the reference can be made without Triton.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import io
import json
import sys
from pathlib import Path
from typing import TYPE_CHECKING

from common import (IMAGE_SIZE, MODEL_DIR, PARITY_MEAN_COS, PARITY_MIN_COS, RESULTS, TEXTS,
                    get_logger, image_paths, parity_failures, require_cuda, write_json)

if TYPE_CHECKING:
    import numpy as np

log = get_logger("parity")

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
    import numpy as np

    a = a / np.linalg.norm(a, axis=1, keepdims=True)
    b = b / np.linalg.norm(b, axis=1, keepdims=True)
    return (a * b).sum(axis=1)


def top1(img: np.ndarray, txt: np.ndarray) -> list[int]:
    return (img @ txt.T).argmax(axis=1).tolist()


def _load_text_pre():
    path = Path(__file__).resolve().parents[1] / "triton/model_repository/text_pre/1/model.py"
    spec = importlib.util.spec_from_file_location("clipstral_text_pre", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _framed_cases() -> tuple[list[str], list[list[int]]]:
    """Create deterministic raw strings whose actual framed lengths are 16/64/128."""
    text_pre = _load_text_pre()
    from tokenizers import Tokenizer
    tokenizer = Tokenizer.from_file(str(MODEL_DIR / "tokenizer.json"))
    candidates = ["a", "an image", "the red bicycle", "a small photo of a cat", "blue sky and trees"]
    cases, rows = [], []
    for target in (16, 64, 128):
        found = None
        for phrase in candidates:
            for repeat in range(1, 500):
                raw = ((phrase + " ") * repeat).strip()
                tokens = tokenizer.encode(raw, add_special_tokens=False).ids
                framed = text_pre.frame_ids(tokens, max_len=target)
                if len(framed) == target and len(tokens) == target - 2:
                    found = (raw, framed)
                    break
            if found:
                break
        if not found:
            raise RuntimeError(f"could not construct a raw string with framed length {target}")
        cases.append(found[0])
        rows.append(found[1])
    return cases, rows


def _image_data():
    paths = image_paths()
    blobs = [path.read_bytes() for path in paths]
    identities = [{"name": p.name, "sha256": hashlib.sha256(b).hexdigest()} for p, b in zip(paths, blobs)]
    return blobs, identities


def _load_torch_inputs():
    import torch
    from PIL import Image
    from transformers import AutoImageProcessor, AutoModel, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(MODEL_DIR, trust_remote_code=True)
    proc = AutoImageProcessor.from_pretrained(MODEL_DIR, trust_remote_code=True, transform="squash",
                                              size=IMAGE_SIZE, use_cv2_resize=True)
    return torch, Image, AutoModel, tok, proc


def write_reference(path: Path) -> int:
    torch, Image, AutoModel, tok, proc = _load_torch_inputs()
    blobs, identities = _image_data()
    texts, rows = _framed_cases()
    captions = list(RETRIEVAL.values())
    caption_enc = tok(captions, padding=True, return_tensors="pt")
    # The captions are framed by the Hugging Face tokenizer; assert this agrees with Triton's framing.
    text_pre = _load_text_pre()
    cap_rows = [text_pre.frame_ids(tok.backend_tokenizer.encode(s, add_special_tokens=False).ids) for s in captions]
    cap_ids, cap_mask = text_pre.pad_batch(cap_rows)
    caption_ids = torch.tensor(cap_ids, dtype=torch.long)
    caption_mask = torch.tensor(cap_mask, dtype=torch.long)
    if not torch.equal(caption_ids, caption_enc.input_ids) or not torch.equal(caption_mask, caption_enc.attention_mask):
        raise RuntimeError("Hugging Face caption framing differs from Triton text_pre framing")

    px = proc([Image.open(io.BytesIO(b)).convert("RGB") for b in blobs],
              return_tensors="pt")["pixel_values"]
    if not torch.isfinite(px).all():
        raise RuntimeError("image preprocessor produced non-finite input values")
    model = AutoModel.from_pretrained(MODEL_DIR, trust_remote_code=True, dtype=torch.float32).cuda().eval()
    # Rows have different lengths: each request is independently padded to its true framed length.
    texts_out = []
    with torch.inference_mode():
        for ids in rows:
            ti = torch.tensor([ids], dtype=torch.long, device="cuda")
            texts_out.append(model.get_text_features(ti, torch.ones_like(ti)).float().cpu().tolist()[0])
        captions_out = model.get_text_features(caption_ids.cuda(), caption_mask.cuda()).float().cpu().numpy()
        images_out = model.get_image_features(px.cuda()).float().cpu().numpy()
    data = {"version": 1, "texts": texts, "framed_ids": rows, "framed_lengths": [len(r) for r in rows],
            "captions": captions, "image_identities": identities,
            "reference": {"text": texts_out, "captions": captions_out.tolist(),
                          "image": images_out.tolist()}}
    write_json(path, data)
    return 0


def check_reference(reference_path: Path, output_path: Path) -> int:
    import numpy as np
    import triton_io

    reference = json.loads(reference_path.read_text())
    if reference.get("version") != 1:
        raise ValueError("unsupported or missing reference version")
    blobs, identities = _image_data()
    if identities != reference["image_identities"]:
        raise ValueError("image files or ordering differ from the saved reference")
    texts, captions = reference["texts"], reference["captions"]
    if reference.get("framed_lengths") != [16, 64, 128] or len(texts) != 3 or captions != list(RETRIEVAL.values()):
        raise ValueError("reference text cases or retrieval captions do not match this parity script")
    from tokenizers import Tokenizer
    tokenizer = Tokenizer.from_file(str(MODEL_DIR / "tokenizer.json"))
    text_pre = _load_text_pre()
    framed = [text_pre.frame_ids(tokenizer.encode(s, add_special_tokens=False).ids)
              for s in texts]
    if framed != reference.get("framed_ids") or [len(row) for row in framed] != [16, 64, 128]:
        raise ValueError("saved framed token IDs do not match the model tokenizer and text_pre")
    client = triton_io.connect()
    # Batch one requests preserve the distinct dynamic sequence lengths and all 16 images.
    text_out = np.concatenate([triton_io.embed_texts(client, [text]) for text in texts], axis=0)
    caption_out = np.concatenate([triton_io.embed_texts(client, [caption]) for caption in captions], axis=0)
    image_out = np.concatenate([triton_io.embed_images(client, [blob]) for blob in blobs], axis=0)
    ref = reference["reference"]
    rtext, rcaptions, rimages = (np.asarray(ref[k], dtype=np.float32) for k in ("text", "captions", "image"))
    raw = {"text": text_out, "captions": caption_out, "image": image_out}
    all_arrays = [*raw.values(), rtext, rcaptions, rimages]
    # NumPy would broadcast a width-1 row against a full one and report a cosine of 1: shapes must match exactly
    shape_failures = [f"{label} shape {got.shape} differs from the reference {want.shape} or is not (rows, width)"
                      for label, got, want in (("text", text_out, rtext), ("captions", caption_out, rcaptions),
                                               ("image", image_out, rimages))
                      if got.shape != want.shape or got.ndim != 2]
    if not shape_failures and len({a.shape[1] for a in (text_out, caption_out, image_out)}) != 1:
        shape_failures.append("text and image embeddings differ in width")
    finite = all(np.isfinite(a).all() for a in all_arrays)
    text_values = text_out if shape_failures else np.concatenate([text_out, caption_out])
    ref_text_values = rtext if shape_failures else np.concatenate([rtext, rcaptions])
    rows = {}
    valid_norms = not shape_failures and all(np.all(np.linalg.norm(a, axis=1) > 0) for a in
                                             (text_values, ref_text_values, image_out, rimages))
    if shape_failures:
        rows = {"triton_text": {"min": None, "mean": None, "n": len(text_values)},
                "triton_image": {"min": None, "mean": None, "n": len(image_out)}}
        failures, retrieval = shape_failures, {"triton_matches_fp32": None}
    elif finite and valid_norms:
        # Include retrieval captions in the text modality cosine statistics.
        text_cos = cosines(text_values, ref_text_values)
        image_cos = cosines(image_out, rimages)
        for modality, values in (("text", text_cos), ("image", image_cos)):
            rows[f"triton_{modality}"] = {"min": float(values.min()), "mean": float(values.mean()), "n": len(values)}
        pick_ids = list(RETRIEVAL)
        ref_picks = top1(rimages[pick_ids], rcaptions)
        actual_picks = top1(image_out[pick_ids], caption_out)
        failures = parity_failures(rows, actual_picks == ref_picks)
        retrieval = {"reference_top1": ref_picks, "triton_top1": actual_picks,
                     "triton_matches_fp32": actual_picks == ref_picks}
    else:
        rows = {"triton_text": {"min": None, "mean": None, "n": len(text_values)},
                "triton_image": {"min": None, "mean": None, "n": len(image_out)}}
        failures = ["reference or Triton inputs/outputs are non-finite or contain zero-norm embeddings"]
        retrieval = {"triton_matches_fp32": None}
    report = {"thresholds": {"min_cos": PARITY_MIN_COS, "mean_cos": PARITY_MEAN_COS},
              "cosine_vs_fp32": rows, "retrieval": retrieval,
              "finite": finite, "failures": failures, "passed": not failures}
    write_json(output_path, report)
    for failure in failures:
        log.error("parity: %s", failure)
    return 0 if not failures else 1


def cycle1_main() -> int:
    """Original no-argument cycle 1 parity behavior."""
    require_cuda()
    import torch
    import triton_io
    from PIL import Image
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
    report = {"thresholds": {"min_cos": PARITY_MIN_COS, "mean_cos": PARITY_MEAN_COS}, "cosine_vs_fp32": {}, "retrieval": {}}
    for variant in ("bf16", "triton"):
        for modality in ("text", "image"):
            c = cosines(emb[variant][modality], emb["fp32"][modality])
            row = {"min": round(float(c.min()), 5), "mean": round(float(c.mean()), 5), "n": len(c)}
            report["cosine_vs_fp32"][f"{variant}_{modality}"] = row
            log.info("%s %s vs fp32: %s", variant, modality, row)
    idx = list(RETRIEVAL)
    picks = {v: top1(emb[v]["image"][idx], emb[v]["captions"]) for v in ("fp32", "bf16", "triton")}
    for v, p in picks.items():
        report["retrieval"][v] = {"top1": p, "accuracy": sum(a == b for a, b in zip(p, range(len(idx)))) / len(idx)}
        log.info("retrieval %s: top-1 %s, accuracy %.3f", v, p, report["retrieval"][v]["accuracy"])
    report["retrieval"]["triton_matches_fp32"] = picks["triton"] == picks["fp32"]
    failures = parity_failures(report["cosine_vs_fp32"], report["retrieval"]["triton_matches_fp32"])
    for failure in failures:
        log.error("parity: %s", failure)
    report["failures"] = failures
    report["passed"] = not failures
    write_json(RESULTS / "parity.json", report)
    if failures:
        sys.stderr.write("PARITY FAILED: see results/parity.json\n")
        return 1
    log.info("parity passed")
    return 0


def main(argv=None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    if not args:
        return cycle1_main()
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--write-reference", type=Path, metavar="PATH")
    mode.add_argument("--check-reference", type=Path, metavar="PATH")
    parser.add_argument("--output", type=Path, help="diagnostic JSON destination (required with --check-reference)")
    parsed = parser.parse_args(args)
    require_cuda()
    if parsed.write_reference:
        if parsed.output:
            parser.error("--output is only used with --check-reference")
        return write_reference(parsed.write_reference)
    if parsed.output is None:
        parser.error("--check-reference requires --output PATH")
    return check_reference(parsed.check_reference, parsed.output)


if __name__ == "__main__":
    sys.exit(main())
