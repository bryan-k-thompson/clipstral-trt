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

## Native TensorRT vs ONNX Runtime CUDA (cycle 2)

The same Triton server, ensembles, preprocessors and gRPC interface, with the encoder swapped: the native
TensorRT FP16 engines (`text_trt`, `image_trt`) against the same exported graphs run by the ONNX Runtime CUDA
execution provider (`text_ort`, `image_ort`). ORT TensorRT EP and compiled PyTorch are not part of this comparison.

**Feasibility.** Before any timing, the ORT encoders had to fit on the GPU, match the fp32 reference, and
run their compute on the GPU. All three held (`results/cycle2/feasibility/`): peak device memory 7,102 MiB,
parity passed, and every CPU-assigned node in the serving log is shape or control work (Slice, Concat,
Gather and similar), none of it encoder compute.

**Method.** Open-loop Poisson replay of batch-one requests through the ensembles, so a slow server cannot slow
the arrivals down. Text is an even mix of 16-, 64- and 128-token inputs; images are JPEGs. Both backends in a
pair replay the same seeded trace; its hash covers the order, ids and offsets of the requests, and the payloads come
from the pinned asset set. Each rate runs a 15 s warm-up and a 60 s measured window. A rate passes
when every request completes without error, the queue drains within 1 s, and p95 latency stays under the
target: 20 ms for text, 75 ms for images. Throughput is completions divided by elapsed time including the drain,
at the highest passing rate. One backend is loaded at a time, in three pairs ordered native-ORT, ORT-native,
native-ORT. Rates start at 30 text/s or 10 images/s, double until a miss, then bisect. An arm with no pass gets
a downward probe (half the lowest rate run, down to an eighth of the start). A miss below an arm's lowest pass is ignored.

Three refinements were added while running and are not in the original plan:

- **Settle.** Before each rate the server must execute nothing for 3 s. An earlier run let a rate inherit the
  backlog of the overloaded rate before it and recorded a false miss, so all native data from that run was set
  aside and rerun (`make cycle2-bench` resumes from what is saved).
- **Overload cap.** Sending stops once unanswered arrivals exceed three seconds' worth (at least 30); the rate is a miss.
  At 160 images/s the Triton Python backend crashed (signal 11 in `libtriton_python.so`, after "failed to
  allocate pinned system memory") under a deep backlog. Pair 3 ran with both changes. Pair 1 native ran with settle only and
  pair 2 native with both, and the cap changes only how an overloaded window ends (a miss either way). The ORT sessions of
  pairs 1 and 2 ran before settle existed but never overloaded (no timeouts, drain at most 0.07 s), so they are unaffected.
- **Contamination check.** Device memory, utilization, compute processes and other containers are recorded
  before and after every session. A session is rerun, never averaged in, if device memory moved by more than 300 MiB
  or anything else touched the GPU. Two ORT sessions in pair 3 were rerun for this (memory fell by 485 and
  636 MiB with no other GPU process added); the third attempt was clean.

**Results** (highest passing rate; throughput in embeddings per second, p95 in ms)

| pair | kind | native rate | native /s | native p95 | ORT rate | ORT /s | ORT p95 |
|---:|---|---:|---:|---:|---:|---:|---:|
| 1 | text | 255 | 257.7 | 19.6 | none | | |
| 2 | text | 187.5 | 189.2 | 19.3 | none | | |
| 3 | text | 195 | 196.8 | 19.8 | none | | |
| 1 | image | 82.5 | 82.8 | 72.2 | 33.8 | 34.2 | 74.4 |
| 2 | image | 105 | 103.4 | 74.1 | 33.8 | 32.5 | 66.5 |
| 3 | image | 100 | 97.4 | 64.5 | 28.8 | 28.8 | 68.5 |

Native ceilings differ between sessions: **text 187-255/s, image 82-105/s**. The cause of that spread is not
identified, so the figures are reported as ranges and not averaged. Neither verdict depends on it.

**Claim 1: native sustains at least 1.20x ORT text throughput at p95 under 20 ms. Holds under the preregistered rule, as an unbounded ratio.**
ORT passed no text rate in any pair, at the rates the sweep ran (3.75-30/s); rates between those points and above 30/s were not run at 20 ms. Its p95 at the lowest rates run:

| pair | 3.75/s | 7.5/s | 15/s | 30/s |
|---:|---:|---:|---:|---:|
| 1 | 48.9 | 38.3 | 20.9 | 21.2 |
| 2 | 54.1 | 41.6 | 21.8 | 22.5 |
| 3 | 55.5 | 37.7 | 27.2 | 27.5 |

ORT missed 20 ms by 1-7.5 ms at 15 and 30/s and was slower still at lower rates (p95 falls as the rate rises, so
the lowest rates are not a better operating point). No ratio can be computed, because ORT has no passing
throughput to divide by. It does not show ORT is far from 20 ms at its best rate: only that no rate run reached it.

The preregistered sweeps cannot give a comparison at a p95 limit of 30 or 50 ms: ORT text was run only up to
30/s, and native pairs 2 and 3 stop at 240/s. A separate exploratory run covers it (below). It does not change
the verdict above.

**Claim 2: on JPEGs at p95 under 75 ms, ORT reaches at least 90% of native throughput. Falsified.**
ORT/native was 0.413, 0.315 and 0.295 (median 0.315, range 0.295-0.413). Even against the lowest native ceiling
(82.5/s) ORT reached 41%.

**Which to serve.** Native TensorRT for both. For text at a 20 ms p95 target ORT met no rate. For images it
carries about a third of the native rate at the same latency target.

**Limits of this comparison.** Three pairs on one machine. The native run that settled and capped overload
differs from an earlier discarded run (text 277-315/s, image 110/s) that had neither; that run's ceilings are
higher and its cause is also unidentified. The 128-token bucket of the best native text rate in pairs 1 and 3 was
20.3 ms p95 while the overall p95 passed; the target applies to the whole mix. The desktop and other containers
share the GPU (about 3.3 GB in use before any server starts), which is why the contamination check exists.
The check compares the GPU's processes at the start and end of a session, so a transient process that starts and
exits inside a session would not be seen. The published sweeps paused a fixed 2 s between the warm-up and the measured window; the harness now waits
for the server to be idle there instead, and the published sweeps were not repeated with that change.
A spot check of this repository on the same machine, run with the current harness, repeated ORT's 20 images/s
point five times and passed each time (p95 58-66 ms; the three published pairs measured 53.1, 55.0 and 59.4 ms).
One earlier single run at that rate missed 75 ms (p95 79.4 ms) and was not reproduced; its cause is unknown.
Neither result is part of the sweeps or the verdicts.

**Exploratory diagnostic: text at 30 and 50 ms.** Run after the sweeps, one session per arm, at fixed rates
on pair 1's text traces (`uv run --frozen python3 scripts/cycle2_bench.py --diagnostic`; files in
`results/cycle2/diagnostics/`). It was not preregistered, is a single run per backend, and supports no verdict.
Both sessions were clean (device memory 2,291 MiB before and after, no other GPU process).

| backend | rate /s | completed /s | p95 ms | note |
|---|---:|---:|---:|---|
| ORT | 45 | 44.9 | 29.9 | |
| ORT | 60 | 60.0 | 31.0 | |
| ORT | 90 | 89.9 | 39.4 | |
| ORT | 120 | 121.0 | 54.7 | client-limited |
| ORT | 180 | 175.1 | 1,247 | client-limited, saturated |
| ORT | 240 | 178.9 | 3,795 | overloaded; 11,676 of 14,409 arrivals never sent (overload cap) |
| native | 270 | 270.7 | 24.9 | client-limited |
| native | 300 | 300.1 | 26.6 | client-limited |
| native | 360 | 363.5 | 45.5 | client-limited |
| native | 420 | 420.8 | 154.3 | client-limited |

"Client-limited" means the load generator's own scheduling lag exceeded 5 ms at p99, so those latencies include
some client delay. A pass is then conservative; a miss is ambiguous unless the p95 is far above the lag. The
pair 1 sweep points at 360/s and 480/s were client-limited too (lag p99 7.4 and 8.4 ms) and measured 38.0 and
2,114 ms, so the sweeps and this run agree that 360/s misses 30 ms.

| p95 limit | ORT best passing rate (first failing) | native best passing rate (first failing) | native / ORT |
|---|---:|---:|---:|
| 30 ms | 44.9/s (60) | 300.1/s (360) | 6.7x; between 5.0x and 8.0x |
| 50 ms | 89.9/s (120, ambiguous; 180 is a clear miss) | 363.5/s (420) | 4.0x; between 2.0x and 4.7x |

ORT's ceiling is bracketed at 30 ms by 60/s. At 50 ms the 120/s miss is ambiguous (p95 54.7 ms, p99 client lag 5.4 ms, maximum 18.1 ms), so the bracket is taken at 180/s, which is saturated; the native ceilings are bracketed to one rate step. Neither range is a measured confidence interval. Native text is several times faster than ORT at these looser
limits as well, which agrees with the 20 ms result, but the ratio is not preregistered and rests on one run per backend.
In the 240/s ORT window the recorded drain is negative, an artefact of the unsent arrivals; the rate is a miss either way.

Reproduce with `make cycle2-bench` (hours; needs an otherwise idle GPU; resumable) and regenerate the summary with
`make cycle2-report`, which writes `results/cycle2/summary.csv` and `summary.json`. Raw rate files, traces and
session records are under `results/cycle2/sweeps/`. `make cycle2-spike` collects the feasibility evidence.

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
