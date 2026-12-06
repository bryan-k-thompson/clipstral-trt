# Clipstral on TensorRT + Triton. `make all` runs the whole pipeline; each step fails loudly.
SHELL := /bin/bash
.SHELLFLAGS := -euo pipefail -c
PY := uv run --frozen python3
STOP := docker rm -f "$${TRITON_NAME:-clipstral-triton}" >/dev/null 2>&1 || true  # serve.sh's container name

.PHONY: all setup assets export engines bench-torch serve parity bench-triton report query clip stop test cycle2-spike cycle2-bench cycle2-report

all: setup assets export engines stop bench-torch  ## the Triton steps run here so Triton stops even if one fails
	trap '$(STOP)' EXIT; scripts/serve.sh; $(PY) scripts/parity.py; $(PY) scripts/bench_triton.py; $(PY) scripts/report.py

setup:            ## Python 3.13 venv with pinned CUDA 13.0 PyTorch
	uv sync --frozen

assets:           ## model weights at a pinned revision + 16 sample images
	$(PY) scripts/fetch_assets.py

export:           ## FP16 ONNX graphs for both encoders
	$(PY) scripts/export_onnx.py

engines:          ## TensorRT engines (TensorRT 26.07 container) + trtexec timings
	scripts/build_engines.sh

bench-torch:      ## PyTorch bf16 baseline; run with Triton stopped
	$(PY) scripts/bench_torch.py

serve:            ## Triton 26.07 on :18000 (HTTP) / :18001 (gRPC)
	scripts/serve.sh

parity:           ## Triton and PyTorch bf16 vs PyTorch fp32; must pass before any numbers are reported
	$(PY) scripts/parity.py

bench-triton:
	$(PY) scripts/bench_triton.py

cycle2-spike:       ## collect ORT CUDA feasibility evidence for manual placement review
	$(PY) scripts/spike_cycle2.py

cycle2-bench:       ## three paired native/ORT replay sweeps (GPU, hours); the script stops Triton on every exit
	trap '$(STOP)' EXIT; $(PY) scripts/cycle2_bench.py

cycle2-report:      ## regenerate results/cycle2/summary.csv and summary.json from the saved sweeps (CPU)
	$(PY) scripts/report_cycle2.py

report:           ## results.json, results.csv, env.json, chart.png
	$(PY) scripts/report.py

query:            ## text-to-image search through Triton
	$(PY) scripts/query.py

clip: serve       ## record results/clip.gif with vhs
	trap '$(STOP)' EXIT; env -u MAKELEVEL -u MAKEFLAGS -u MFLAGS vhs clip.tape

stop:
	$(STOP)

test:             ## CPU-only tests, as CI runs them
	uvx pytest -q tests_cpu
	python3 -m compileall -q scripts tests_cpu triton
