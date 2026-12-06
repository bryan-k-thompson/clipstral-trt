"""Shared settings, inputs, CUDA guard, timing and VRAM sampling.

Imports only the standard library at module level, so the CPU tests can import it.
"""

import json
import logging
import math
import os
import statistics
import subprocess
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MODEL_ID = "mistralai/Mistral-Multimodal-Embed-1B"
MODEL_REVISION = "bfdaf7bd6fd65a1c3c5cbb3cecf884ce153751ff"
MODEL_DIR = ROOT / "models" / "Mistral-Multimodal-Embed-1B"
ONNX_DIR = ROOT / "models" / "onnx"
ENGINE_DIR = ROOT / "engines"
RESULTS = ROOT / "results"
ASSETS_DIR = ROOT / "data" / "images"
ASSETS_COMMIT = "efb6abb3c548c395a31062c6f64a798ea57381aa"
ASSETS_URL = f"https://raw.githubusercontent.com/mistralai/mistral-multimodal-embed/{ASSETS_COMMIT}/assets/images"
N_IMAGES = 16
IMAGE_SIZE = 448
IMAGE_MEAN = (0.48145466, 0.4578275, 0.40821073)
IMAGE_STD = (0.26862954, 0.26130258, 0.27577711)
MAX_BATCH = 32
MAX_TEXT_LEN = 128
BATCHES = (1, 8, 32)
EMBED_DIM = 1024
PARITY_MIN_COS = 0.99
PARITY_MEAN_COS = 0.995

TEXTS = [
    "a red bicycle leaning against a wall", "un vélo rouge contre un mur",
    "a bowl of ramen with a soft egg", "eine Katze schläft auf dem Sofa",
    "the night skyline of a big city", "un perro corriendo en la playa",
    "a snowy mountain at sunrise", "una tazza di caffè su un tavolo di legno",
    "people crossing a busy street", "a lighthouse on a rocky coast",
    "桜の木の下でピクニック", "a child flying a kite in a park",
    "a plate of fresh sushi", "城市夜晚的霓虹灯",
    "an old wooden boat on a lake", "um mercado de frutas ao ar livre",
    "a gothic cathedral", "iconic windmill",
    "a statue in a sunny square", "a train crossing a stone bridge",
    "a close-up of a sunflower", "una biblioteca con estanterías altas",
    "a dog wearing sunglasses", "ein roter Sportwagen auf der Autobahn",
    "a hot air balloon over a valley", "a cup of tea and a book",
    "a crowded stadium at night", "un pont suspendu dans le brouillard",
    "a laptop on a desk by a window", "a field of lavender in summer",
    "a black and white photo of a street", "two horses grazing in a meadow",
]


def get_logger(name: str) -> logging.Logger:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s", stream=sys.stderr)
    return logging.getLogger(name)


def require_cuda() -> None:
    """Exit with status 2 unless PyTorch sees a CUDA GPU. Never fall back to CPU."""
    try:
        import torch
    except ImportError:
        sys.exit("ERROR: PyTorch is not installed; this script needs a CUDA GPU (run `uv sync`).")
    if not torch.cuda.is_available():
        sys.stderr.write("ERROR: CUDA is not available; this demo runs on the GPU only and never falls back to CPU.\n")
        sys.exit(2)
    name = torch.cuda.get_device_name(0)
    get_logger("cuda").info("CUDA device: %s (sm_%d%d), torch %s", name, *torch.cuda.get_device_capability(0), torch.__version__)


def encoder_text_len(env=os.environ) -> int:
    """TEXT_LEN for the encoder timings (as build_engines.sh): an integer inside the engine profile, 2-128."""
    raw = env.get("TEXT_LEN") or "32"
    if not raw.strip().isdigit() or not 2 <= int(raw) <= MAX_TEXT_LEN:
        sys.exit(f"ERROR: TEXT_LEN={raw!r} must be an integer from 2 to {MAX_TEXT_LEN} (the text engine's range).")
    return int(raw)


def image_paths() -> list[Path]:
    paths = [ASSETS_DIR / f"image_{i:02d}.jpg" for i in range(N_IMAGES)]
    missing = [p.name for p in paths if not p.exists()]
    if missing:
        sys.exit(f"ERROR: missing images {missing}; run `make assets` first.")
    return paths


def repeat_to(items: list, n: int) -> list:
    """The first n items, cycling through the list when it is shorter than n."""
    return [items[i % len(items)] for i in range(n)]


def summarize(latencies_ms: list[float], batch: int) -> dict:
    """p50/p95 latency in ms and throughput in items per second."""
    qs = statistics.quantiles(latencies_ms, n=100, method="inclusive")
    mean = statistics.fmean(latencies_ms)
    return {
        "batch": batch,
        "p50_ms": round(statistics.median(latencies_ms), 3),
        "p95_ms": round(qs[94], 3),
        "items_per_s": round(batch * 1000.0 / mean, 1),
        "n": len(latencies_ms),
    }


def time_calls(fn, warmup: int = 5, iters: int = 50, sync=None) -> list[float]:
    """Wall-clock latency of fn() in ms; sync() (e.g. torch.cuda.synchronize) runs before each stop."""
    for _ in range(warmup):
        fn()
    if sync:
        sync()
    out = []
    for _ in range(iters):
        t0 = time.perf_counter()
        fn()
        if sync:
            sync()
        out.append((time.perf_counter() - t0) * 1000.0)
    return out


def gpu_used_mib() -> int:
    out = subprocess.run(
        ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits", "-i", "0"],
        check=True, capture_output=True, text=True,
    )
    return int(out.stdout.strip())


class VramSampler:
    """Polls nvidia-smi and reports the peak device memory used above the level seen at start.

    One failed poll is skipped (nvidia-smi under WSL fails now and then); MAX_MISSED polls in a row make the
    peak unmeasured, and reading it then raises.
    """

    MAX_MISSED = 5

    def __init__(self, interval_s: float = 0.2) -> None:
        self.interval_s = interval_s
        self.idle = self._peak = gpu_used_mib()
        self.error: Exception | None = None
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def _run(self) -> None:
        missed = 0
        while not self._stop.is_set():
            try:
                self._peak = max(self._peak, gpu_used_mib())
                missed = 0
            except Exception as exc:  # noqa: BLE001 - surfaced by .peak, never reported as a number
                missed += 1
                if missed >= self.MAX_MISSED:
                    self.error = exc
                    return
            time.sleep(self.interval_s)

    def __enter__(self) -> "VramSampler":
        self._thread.start()
        return self

    def __exit__(self, *exc) -> None:
        self._stop.set()
        self._thread.join()

    @property
    def peak(self) -> int:
        if self.error is not None:
            raise RuntimeError(f"VRAM sampling failed, peak not measured: {self.error!r}")
        return self._peak

    @property
    def delta_mib(self) -> int:
        return self.peak - self.idle


def parity_passed(path: Path = RESULTS / "parity.json") -> bool:
    """True only when the parity check ran and passed. Benchmarks refuse to report otherwise."""
    try:
        data = json.loads(path.read_text())
    except (OSError, ValueError):
        return False
    return data.get("passed") is True


def parity_failures(cosine_rows: dict, triton_matches_fp32: bool) -> list[str]:
    """Reasons the Triton output fails parity; empty means pass. Rows are {"triton_text": {"min", "mean"}, ...}."""
    failures = []
    for modality in ("text", "image"):
        row = cosine_rows.get(f"triton_{modality}")
        if row is None:
            failures.append(f"no triton {modality} cosines")
        elif not all(math.isfinite(row[k]) for k in ("min", "mean")) or row["min"] < PARITY_MIN_COS \
                or row["mean"] < PARITY_MEAN_COS:  # NaN compares False, so check finiteness first
            failures.append(f"triton {modality} min {row['min']:.5f} / mean {row['mean']:.5f} below "
                            f"{PARITY_MIN_COS} / {PARITY_MEAN_COS}")
    if not triton_matches_fp32:
        failures.append("triton retrieval top-1 differs from the fp32 reference")
    return failures


def write_json(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(f".{path.name}.tmp")  # rename into place: a reader never sees half a file
    try:
        temp.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n")
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)
    get_logger("io").info("wrote %s", path)
