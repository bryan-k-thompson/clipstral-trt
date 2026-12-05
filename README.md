# Clipstral on TensorRT + Triton

Mistral's multilingual text-and-image embedding model
([`mistralai/Mistral-Multimodal-Embed-1B`](https://huggingface.co/mistralai/Mistral-Multimodal-Embed-1B),
1.24B parameters, Apache-2.0) served as two FP16 TensorRT engines behind NVIDIA Triton Inference Server,
measured against the PyTorch path from the model card on one RTX 5080.

Clients send raw UTF-8 text or encoded image bytes over gRPC and get back L2-normalised 1024-d embeddings.
Text and images land in the same space, so a German or French query finds the right photo:

![Text-to-image search through Triton](results/clip.gif)

## What is in the box

```
text_embed  (ensemble)  TEXT bytes  -> text_pre  (Python: tokenizer, BOS/EOS, right padding) -> text_trt  (FP16 engine) -> EMBEDDING
image_embed (ensemble)  IMAGE bytes -> image_pre (Python: decode, 448x448 squash, normalise)  -> image_trt (FP16 engine) -> EMBEDDING
```

- `scripts/export_onnx.py` exports both encoders to ONNX. TensorRT has no complex type, so the model's
  complex rotary embeddings are rewritten with real cos/sin, and the fused RMSNorm op is written out explicitly.
  The script checks that the rewrite leaves the PyTorch embeddings unchanged (min cosine 1.000000 text,
  0.999945 image) before it exports.
- `scripts/build_engines.sh` builds the engines with `trtexec` in the TensorRT 26.07 container (dynamic
  batch 1-32, text length 2-128) and times them.
- `triton/` holds the model repository and a Dockerfile that adds the three preprocessing packages to
  the Triton 26.07 image. Both preprocessors reproduce the Hugging Face processor exactly (identical token
  ids; pixel difference 0.0). The model pools at the EOS token, so `text_pre` keeps EOS when it truncates
  and rejects any row that does not end with it.
- `scripts/parity.py` compares Triton and PyTorch bf16 with a PyTorch fp32 reference. The Triton benchmark
  and the report refuse to run unless it passed.

## Results

RTX 5080 (16 GB, SM 12.0), driver 610.88, WSL2. Median (p50) and 95th-percentile latency; throughput in
embeddings per second. Batch 1 x 8 means eight concurrent clients each sending one item.

**Encoder only** (PyTorch bf16 eager vs the TensorRT FP16 engine timed by `trtexec`; text at 32 tokens on both)

| modality | batch | PyTorch p50 / p95 ms | PyTorch /s | TensorRT p50 / p95 ms | TensorRT /s | p50 speed-up |
|---|---:|---:|---:|---:|---:|---:|
| text | 1 | 7.08 / 13.44 | 120 | 1.79 / 2.10 | 532 | 3.95x |
| text | 8 | 7.52 / 15.19 | 910 | 2.06 / 2.31 | 3,808 | 3.65x |
| text | 32 | 13.92 / 14.70 | 2,264 | 7.36 / 7.97 | 4,277 | 1.89x |
| image | 1 | 13.19 / 21.23 | 68 | 7.32 / 7.81 | 137 | 1.80x |
| image | 8 | 87.86 / 88.81 | 91 | 48.01 / 49.34 | 166 | 1.83x |
| image | 32 | 393.90 / 397.28 | 81 | 208.15 / 210.43 | 154 | 1.89x |

**End to end** (raw text or JPEG bytes in, embeddings on the host out: PyTorch in-process vs Triton over gRPC)

| modality | batch | PyTorch p50 / p95 ms | PyTorch /s | Triton p50 / p95 ms | Triton /s | p50 speed-up |
|---|---:|---:|---:|---:|---:|---:|
| text | 1 | 8.31 / 17.71 | 101 | 4.60 / 5.29 | 209 | 1.81x |
| text | 8 | 8.85 / 17.30 | 777 | 5.26 / 5.64 | 1,521 | 1.68x |
| text | 32 | 11.49 / 14.82 | 2,645 | 6.62 / 7.16 | 4,780 | 1.74x |
| text | 1 x 8 | | | 5.47 / 13.08 | 1,204 | |
| image | 1 | 22.75 / 33.09 | 42 | 19.99 / 22.61 | 49 | 1.14x |
| image | 8 | 155.47 / 164.24 | 51 | 112.02 / 119.81 | 71 | 1.39x |
| image | 32 | 640.35 / 660.76 | 50 | 542.75 / 581.83 | 59 | 1.18x |
| image | 1 x 8 | | | 59.10 / 67.26 | 143 | |

**GPU memory** above idle (nvidia-smi peak): PyTorch bf16 4,544 MiB, Triton with both engines 4,069 MiB.

![Embeddings per second, log scale](results/chart.png)

**Parity** against PyTorch fp32 (32 multilingual captions, 16 photos; thresholds min 0.99, mean 0.995):

| | text min / mean cosine | image min / mean cosine | retrieval top-1 (8 photo-caption pairs) |
|---|---:|---:|---:|
| Triton, TensorRT FP16 | 0.99997 / 0.99999 | 0.99991 / 0.99997 | 8/8, same picks as fp32 |
| PyTorch bf16 | 0.99987 / 0.99997 | 0.99878 / 0.99967 | 8/8 |

The FP16 engines are closer to fp32 than the bf16 PyTorch baseline is.

**Reading the numbers**

- Both encoder timings use the same boundary: inputs and outputs stay on the GPU. PyTorch gets tensors
  already on the device; `trtexec` in TensorRT 11 skips host-device copies by default (its logs show
  H2D and D2H at 0 ms, and `report.py` rejects any log where they are not). `trtexec` also replays the
  engine as a CUDA graph by default, which eager PyTorch does not do.
- The image encoder is about 1.85x faster at every batch size. Text is 3.7-4x faster at batch 1 and 8,
  where eager PyTorch spends most of a 14-layer pass launching kernels, and 1.9x at batch 32.
- End to end, image throughput is set by CPU work: decoding and resizing full-size JPEGs costs more than
  the encoder at batch 8 and above, in both PyTorch and Triton. Triton's lead there comes from the engine.
  With concurrent clients, the dynamic batcher and four preprocessing instances overlap that CPU work with
  the GPU: 143 images/s from single-image requests, against 49/s for one client.
- End to end, both sides pad each text batch to its longest caption (9-13 tokens).

All raw numbers: `results/results.json`, `results/results.csv`, `results/raw/`. Environment and container
digests: `results/env.json`.

## Reproduce

Needs an NVIDIA GPU with a driver new enough for the 26.07 NGC containers (CUDA 13.3), Docker with the
NVIDIA Container Toolkit, [uv](https://docs.astral.sh/uv/), about 45 GB of disk for the two images, and
about 10 GB for the weights, ONNX graphs and engines.

```bash
make all      # setup, assets, export, engines, PyTorch baseline, serve, parity, Triton benchmark, report, stop
make serve && make query    # then try your own: uv run --frozen python3 scripts/query.py "a red windmill"
make stop
make test     # CPU-only tests (no GPU needed)
```

Every GPU script checks for CUDA first and exits non-zero without it; nothing falls back to the CPU.
Triton listens on ports 18000-18002 (`TRITON_HTTP_PORT`, `TRITON_GRPC_PORT`, `TRITON_METRICS_PORT`); the clients
follow `TRITON_GRPC_PORT`, or `TRITON_GRPC_URL` for another host.

| piece | version |
|---|---|
| TensorRT container | `nvcr.io/nvidia/tensorrt:26.07-py3` (TensorRT 11.1.0, CUDA 13.3) |
| Triton container | `nvcr.io/nvidia/tritonserver:26.07-py3` (Triton 2.71.0) |
| PyTorch baseline | torch 2.14.1+cu130, transformers 5.23.0, Python 3.13 |
| model revision | `bfdaf7bd6fd65a1c3c5cbb3cecf884ce153751ff` |
| sample images | 16 photos from `mistralai/mistral-multimodal-embed` at `efb6abb` (Apache-2.0) |

## Limits

- Images are squashed to a fixed 448x448, which distorts the aspect ratio. The model card's default keeps
  the ratio at variable sizes, which a fixed-shape engine does not cover.
- FP16 only. FP8 and the model's video input were left out.
- Engines are built for one GPU and TensorRT version; rebuild them on other hardware.
- Image preprocessing runs serially inside each request. Large batches of full-size photos are CPU-bound.
- WSL2 does not report per-process GPU memory, so VRAM is the device-wide peak above the level measured
  just before start. Each number is from one run on one machine.
- The committed `trtexec` logs are trimmed to their performance summaries. The PyTorch baseline was rerun
  after a review fix; the TensorRT and Triton numbers are from the first run.

## License

Apache-2.0 (see `LICENSE`). The model weights and sample images are Mistral AI's, also under Apache-2.0,
and are downloaded at run time rather than stored here.
