#!/usr/bin/env bash
# Start Triton using the TensorRT repository, or stage/run an isolated ONNX Runtime repository.
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/.." && pwd)
# Both backends run the same Triton 26.07 image, pinned by digest (the digest in results/env.json).
TRITON_BASE=nvcr.io/nvidia/tritonserver:26.07-py3@sha256:f76300c73eba7dd4c67183210c10b3fef67fb9aa2c18f150cb916387078442f0

stage_ort() {
  local listing dest=$1 source="$ROOT/triton/model_repository"
  local text_ort_config="$source/text_trt/configs/ort.pbtxt"
  local image_ort_config="$source/image_trt/configs/ort.pbtxt"
  local model_dir="$ROOT/models/Mistral-Multimodal-Embed-1B"
  [[ "$dest" = /* ]] || { echo "ERROR: staged repository path must be absolute" >&2; exit 2; }
  # find does not follow a symlink given as its start point while -d does, so a link to a populated directory would
  # pass the empty check; resolve the link first and check, then copy into, the real directory.
  dest=$(realpath -e -- "$dest" 2>/dev/null) || {
    echo "ERROR: staged repository must be an existing empty directory: $dest" >&2
    exit 2
  }
  # a find that fails (a directory that cannot be listed) prints nothing, which must not read as empty
  listing=$(find "$dest" -mindepth 1 -maxdepth 1 -print -quit) || listing=unreadable
  [[ -d "$dest" && -z "$listing" ]] || {
    echo "ERROR: staged repository must be an existing empty directory: $dest" >&2
    exit 2
  }
  for required in "$model_dir/tokenizer.json" "$ROOT/models/onnx/text.onnx" \
    "$ROOT/models/onnx/text.onnx.data" "$ROOT/models/onnx/image.onnx" \
    "$ROOT/models/onnx/image.onnx.data" "$text_ort_config" "$image_ort_config"; do
    [[ -f "$required" ]] || { echo "ERROR: required ORT asset missing: $required" >&2; exit 1; }
  done
  for item in text_pre image_pre text_embed image_embed; do cp -a "$source/$item" "$dest/"; done
  mkdir -p "$dest/text_ort" "$dest/image_ort"
  cp "$text_ort_config" "$dest/text_ort/config.pbtxt"
  cp "$image_ort_config" "$dest/image_ort/config.pbtxt"
  sed -i 's/model_name: "text_trt"/model_name: "text_ort"/' "$dest/text_embed/config.pbtxt"
  sed -i 's/model_name: "image_trt"/model_name: "image_ort"/' "$dest/image_embed/config.pbtxt"
  cp "$model_dir/tokenizer.json" "$dest/text_pre/1/tokenizer.json"
  mkdir -p "$dest/text_ort/1" "$dest/image_ort/1"
  cp --reflink=auto "$ROOT/models/onnx/text.onnx" "$dest/text_ort/1/text.onnx"
  cp --reflink=auto "$ROOT/models/onnx/text.onnx.data" "$dest/text_ort/1/"
  cp --reflink=auto "$ROOT/models/onnx/image.onnx" "$dest/image_ort/1/image.onnx"
  cp --reflink=auto "$ROOT/models/onnx/image.onnx.data" "$dest/image_ort/1/"
}

if [[ ${1:-} == --stage-ort ]]; then
  [[ $# == 2 ]] || { echo "usage: $0 --stage-ort ABSOLUTE_EMPTY_DIR" >&2; exit 2; }
  stage_ort "$2"
  exit 0
fi
if [[ ${1:-} == --ort ]]; then
  [[ $# == 2 ]] || { echo "usage: $0 --ort ABSOLUTE_EMPTY_DIR" >&2; exit 2; }
  REPO=$2
  stage_ort "$REPO"
  NAME=${TRITON_NAME:-clipstral-triton-ort}; IMAGE=${TRITON_IMAGE:-clipstral-triton-ort:26.07}
  HTTP=${TRITON_HTTP_PORT:-18000}; GRPC=${TRITON_GRPC_PORT:-18001}; METRICS=${TRITON_METRICS_PORT:-18002}
  docker build -q --build-arg "TRITON_BASE=$TRITON_BASE" -t "$IMAGE" "$ROOT/triton" >/dev/null
  docker run -d --name "$NAME" --gpus device=0 --shm-size=2g \
    -p "$HTTP:8000" -p "$GRPC:8001" -p "$METRICS:8002" \
    -v "$REPO:/models:ro" "$IMAGE" tritonserver --model-repository=/models \
    --model-control-mode=explicit --load-model=text_pre --load-model=image_pre \
    --load-model=text_ort --load-model=image_ort --load-model=text_embed \
    --load-model=image_embed --log-verbose="${TRITON_LOG_VERBOSE:-0}" >/dev/null
  echo "== waiting for $NAME on :$HTTP"
  for _ in $(seq 1 180); do
    if curl -sf "localhost:$HTTP/v2/health/ready" >/dev/null; then echo "== Triton ready (grpc :$GRPC)"; exit 0; fi
    if [[ $(docker inspect -f '{{.State.Running}}' "$NAME" 2>/dev/null) != true ]]; then break; fi
    sleep 1
  done
  echo "ERROR: Triton did not become ready; container $NAME retained for log capture and caller teardown" >&2
  docker logs --tail 40 "$NAME" >&2 || true
  exit 1
fi

# Original TensorRT cycle 1 behavior (no arguments).
NAME=${TRITON_NAME:-clipstral-triton}
IMAGE=${TRITON_IMAGE:-clipstral-triton:26.07}
HTTP=${TRITON_HTTP_PORT:-18000}; GRPC=${TRITON_GRPC_PORT:-18001}; METRICS=${TRITON_METRICS_PORT:-18002}
REPO=$ROOT/triton/model_repository

for f in text_trt/1/model.plan image_trt/1/model.plan; do
  [[ -f $REPO/$f ]] || { echo "ERROR: $REPO/$f missing; run 'make engines' first" >&2; exit 1; }
done
cp "$ROOT/models/Mistral-Multimodal-Embed-1B/tokenizer.json" "$REPO/text_pre/1/tokenizer.json"
docker build -q --build-arg "TRITON_BASE=$TRITON_BASE" -t "$IMAGE" "$ROOT/triton" >/dev/null
docker rm -f "$NAME" >/dev/null 2>&1 || true
mkdir -p "$ROOT/results/raw"; sleep 3  # let a removed container release its GPU memory
# GPU memory in use before Triton starts; bench_triton.py reports its peak above this level
nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i 0 > "$ROOT/results/raw/triton_idle_mib.txt"
docker run -d --name "$NAME" --gpus all --shm-size=2g \
  -p "$HTTP:8000" -p "$GRPC:8001" -p "$METRICS:8002" -v "$REPO:/models:ro" \
  "$IMAGE" tritonserver --model-repository=/models --log-verbose=0 >/dev/null
echo "== waiting for $NAME on :$HTTP"
for _ in $(seq 1 180); do
  if curl -sf "localhost:$HTTP/v2/health/ready" >/dev/null; then echo "== Triton ready (grpc :$GRPC)"; exit 0; fi
  if [[ $(docker inspect -f '{{.State.Running}}' "$NAME" 2>/dev/null) != true ]]; then break; fi
  sleep 1
done
echo "ERROR: Triton did not become ready; last log lines:" >&2
docker logs --tail 40 "$NAME" >&2 || true
docker rm -f "$NAME" >/dev/null 2>&1 || true
exit 1
