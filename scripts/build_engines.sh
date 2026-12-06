#!/usr/bin/env bash
# Build FP16 TensorRT engines from the ONNX graphs inside the NGC TensorRT container, then time
# each engine at batch 1/8/32 with trtexec. TensorRT 11 builds strongly typed networks, so the
# FP16 weights and casts in the ONNX graph set the precision; no --fp16 flag is needed.
set -euo pipefail

TRT_IMAGE=${TRT_IMAGE:-nvcr.io/nvidia/tensorrt:26.07-py3}
ROOT=$(cd "$(dirname "$0")/.." && pwd)
REPO=triton/model_repository
TEXT_LEN=${TEXT_LEN:-32}   # sequence length used for the timing runs

for f in models/onnx/text.onnx models/onnx/image.onnx; do
  [[ -f "$ROOT/$f" ]] || { echo "ERROR: $f missing; run 'make export' first" >&2; exit 1; }
done
mkdir -p "$ROOT/engines" "$ROOT/results/raw" "$ROOT/$REPO/text_trt/1" "$ROOT/$REPO/image_trt/1"
# Hash the ONNX graphs before trtexec reads them; the record below fails if they changed during the build.
ONNX_BEFORE=$(mktemp)
trap 'rm -f "$ONNX_BEFORE"' EXIT
python3 "$ROOT/scripts/provenance.py" snapshot "$ONNX_BEFORE"

trt() {
  docker run --rm --gpus all -v "$ROOT:/w" -w /w "$TRT_IMAGE" trtexec "$@"
}

echo "== build text engine"
trt --onnx=models/onnx/text.onnx --saveEngine=engines/text.plan \
  --minShapes=input_ids:1x2,attention_mask:1x2 \
  --optShapes=input_ids:8x32,attention_mask:8x32 \
  --maxShapes=input_ids:32x128,attention_mask:32x128 \
  --memPoolSize=workspace:4096M --timingCacheFile=engines/timing.cache --skipInference \
  > results/raw/build_text.txt 2>&1 || { tail -30 "$ROOT/results/raw/build_text.txt" >&2; exit 1; }

echo "== build image engine"
trt --onnx=models/onnx/image.onnx --saveEngine=engines/image.plan \
  --minShapes=pixel_values:1x3x448x448 \
  --optShapes=pixel_values:8x3x448x448 \
  --maxShapes=pixel_values:32x3x448x448 \
  --memPoolSize=workspace:4096M --timingCacheFile=engines/timing.cache --skipInference \
  > results/raw/build_image.txt 2>&1 || { tail -30 "$ROOT/results/raw/build_image.txt" >&2; exit 1; }

cp "$ROOT/engines/text.plan" "$ROOT/$REPO/text_trt/1/model.plan"
cp "$ROOT/engines/image.plan" "$ROOT/$REPO/image_trt/1/model.plan"
echo "== engines copied into $REPO"
# Record the ONNX graphs, their sidecars and both plans, so a server can prove it loads the same graph.
python3 "$ROOT/scripts/provenance.py" record "$(docker image inspect --format '{{index .RepoDigests 0}}' "$TRT_IMAGE")" \
  --onnx "$ONNX_BEFORE"

for b in 1 8 32; do
  echo "== time text batch $b (seq $TEXT_LEN)"
  trt --loadEngine=engines/text.plan --shapes=input_ids:${b}x${TEXT_LEN},attention_mask:${b}x${TEXT_LEN} \
    --warmUp=500 --iterations=200 --duration=0 --percentile=50,95 \
    > "$ROOT/results/raw/trtexec_text_b${b}.txt" 2>&1
  echo "== time image batch $b"
  trt --loadEngine=engines/image.plan --shapes=pixel_values:${b}x3x448x448 \
    --warmUp=500 --iterations=200 --duration=0 --percentile=50,95 \
    > "$ROOT/results/raw/trtexec_image_b${b}.txt" 2>&1
done
echo "== done"
