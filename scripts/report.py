"""Merge the raw benchmark files into results.json, results.csv, env.json and chart.png.

Refuses to run unless the parity check passed. The trtexec parser is stdlib-only so the CPU tests
can import this module without matplotlib.
"""

import csv
import json
import re
import subprocess
import sys

from common import BATCHES, RESULTS, get_logger, parity_passed, write_json

log = get_logger("report")
RAW = RESULTS / "raw"
IMAGES = ("nvcr.io/nvidia/tensorrt:26.07-py3", "nvcr.io/nvidia/tritonserver:26.07-py3")
_PCT = re.compile(r"percentile\((\d+)%\) = ([\d.]+) ms")


def parse_trtexec(text: str, batch: int) -> dict:
    """p50/p95 latency and items/s from a trtexec --percentile=50,95 log. Raises if absent or failed."""
    if "&&&& PASSED" not in text:
        raise ValueError("trtexec log does not report PASSED")
    lat = next((ln for ln in text.splitlines() if "] Latency:" in ln), None)
    qps = re.search(r"Throughput: ([\d.]+) qps", text)
    if lat is None or qps is None:
        raise ValueError("trtexec log has no Latency or Throughput line")
    for copy in ("H2D", "D2H"):  # the PyTorch encoder baseline is GPU-resident, so TensorRT must be too
        m = re.search(rf"{copy} Latency: min = [\d.]+ ms, max = ([\d.]+) ms", text)
        if m is None or float(m.group(1)) != 0:
            raise ValueError(f"trtexec timing includes {copy} copies or does not report them")
    pct = {int(p): float(v) for p, v in _PCT.findall(lat)}
    if 50 not in pct or 95 not in pct:
        raise ValueError("trtexec log lacks the 50th/95th percentiles (run with --percentile=50,95)")
    seq = re.search(r"--shapes=input_ids:\d+x(\d+)", text)
    return {"batch": batch, "p50_ms": pct[50], "p95_ms": pct[95], "items_per_s": round(float(qps.group(1)) * batch, 1),
            "seq_len": int(seq.group(1)) if seq else None}


def _sh(*cmd: str) -> str:
    return subprocess.run(cmd, check=True, capture_output=True, text=True).stdout.strip()


def build_rows(torch_raw: dict, triton_raw: dict, trt_encoder: dict) -> list[dict]:
    rows = []
    for modality in ("text", "image"):
        for kind, fast in (("encoder", trt_encoder[modality]), ("e2e", triton_raw[modality]["e2e"])):
            base = {r["batch"]: r for r in torch_raw[modality][kind]}
            for r in fast:
                conc = r.get("concurrency", 1)
                t = base[r["batch"]] if conc == 1 else None
                if kind == "encoder":
                    where = f"{modality} encoder batch {r['batch']}"
                    for side, row in (("PyTorch (raw/torch.json)", t), ("TensorRT (trtexec --shapes)", r)):
                        if modality == "text" and row.get("seq_len") is None:
                            raise ValueError(f"{where}: seq_len missing for {side}")
                    if t.get("seq_len") != r.get("seq_len"):
                        raise ValueError(f"{where}: PyTorch seq_len {t.get('seq_len')} != TensorRT seq_len "
                                         f"{r.get('seq_len')}; time both at the same shape")
                rows.append({
                    "modality": modality, "path": kind, "batch": r["batch"], "concurrency": conc,
                    "torch_p50_ms": t and t["p50_ms"], "torch_p95_ms": t and t["p95_ms"],
                    "torch_items_per_s": t and t["items_per_s"],
                    "trt_p50_ms": r["p50_ms"], "trt_p95_ms": r["p95_ms"], "trt_items_per_s": r["items_per_s"],
                    "speedup_p50": t and round(t["p50_ms"] / r["p50_ms"], 2),
                })
    return rows


def chart(rows: list[dict], path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    width = 0.2
    series = (("encoder", "torch", "PyTorch bf16 encoder"), ("encoder", "trt", "TensorRT FP16 encoder"),
              ("e2e", "torch", "PyTorch bf16 end to end"), ("e2e", "trt", "Triton end to end"))
    for ax, modality in zip(axes, ("text", "image")):
        for i, (kind, side, label) in enumerate(series):
            vals = [next(r[f"{side}_items_per_s"] for r in rows if r["modality"] == modality and r["path"] == kind
                         and r["batch"] == b and r["concurrency"] == 1) for b in BATCHES]
            ax.bar([x + (i - 1.5) * width for x in range(len(BATCHES))], vals, width, label=label)
        ax.set_xticks(range(len(BATCHES)), [f"batch {b}" for b in BATCHES])
        ax.set_title(f"{modality} embeddings per second (RTX 5080)")
        ax.set_yscale("log")
        ax.grid(axis="y", alpha=0.3)
    axes[0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    log.info("wrote %s", path)


def main() -> int:
    if not parity_passed():
        sys.exit("ERROR: results/parity.json is missing or failed; refusing to report numbers.")
    torch_raw = json.loads((RAW / "torch.json").read_text())
    triton_raw = json.loads((RAW / "triton.json").read_text())
    trt = {m: [parse_trtexec((RAW / f"trtexec_{m}_b{b}.txt").read_text(), b) for b in BATCHES] for m in ("text", "image")}
    rows = build_rows(torch_raw, triton_raw, trt)
    parity = json.loads((RESULTS / "parity.json").read_text())

    env = {
        "gpu": torch_raw["versions"]["gpu"],
        "driver": _sh("nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"),
        "torch": torch_raw["versions"]["torch"], "torch_cuda": torch_raw["versions"]["cuda"],
        "tensorrt": re.search(r"TensorRT v(\d+)", (RAW / "trtexec_text_b1.txt").read_text()).group(1),
        "containers": {img: _sh("docker", "image", "inspect", "-f", "{{index .RepoDigests 0}}", img) for img in IMAGES},
    }
    write_json(RESULTS / "env.json", env)
    write_json(RESULTS / "results.json", {
        "rows": rows, "vram_mib": {"torch_bf16": torch_raw["vram_mib"], "triton_trt_fp16": triton_raw["vram_mib"]},
        "parity": parity, "notes": {
            "encoder": "Both GPU-resident, no host copies (trtexec H2D/D2H 0 ms); text at sequence length 32 on both.",
            "e2e": "Raw text or JPEG bytes in, embeddings on the host out. Triton over gRPC on localhost.",
            "vram": "nvidia-smi peak above the idle level before start (WSL shows no per-process memory).",
        }})
    with (RESULTS / "results.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    log.info("wrote %s", RESULTS / "results.csv")
    chart(rows, RESULTS / "chart.png")
    return 0


if __name__ == "__main__":
    sys.exit(main())
