#!/usr/bin/env bash
# Start Triton (26.07 + preprocessing deps) on the model repository and wait until every model is ready.
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/.." && pwd)
NAME=${TRITON_NAME:-clipstral-triton}
IMAGE=${TRITON_IMAGE:-clipstral-triton:26.07}
HTTP=${TRITON_HTTP_PORT:-18000}; GRPC=${TRITON_GRPC_PORT:-18001}; METRICS=${TRITON_METRICS_PORT:-18002}
REPO=$ROOT/triton/model_repository

for f in text_trt/1/model.plan image_trt/1/model.plan; do
  [[ -f $REPO/$f ]] || { echo "ERROR: $REPO/$f missing; run 'make engines' first" >&2; exit 1; }
done
cp "$ROOT/models/Mistral-Multimodal-Embed-1B/tokenizer.json" "$REPO/text_pre/1/tokenizer.json"
docker build -q -t "$IMAGE" "$ROOT/triton" >/dev/null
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
