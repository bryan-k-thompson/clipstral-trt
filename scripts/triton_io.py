"""Small gRPC client for the two Triton ensembles: raw text / image bytes in, embeddings out."""

import os
import sys

import numpy as np
import tritonclient.grpc as grpcclient

# serve.sh publishes gRPC on TRITON_GRPC_PORT; TRITON_GRPC_URL overrides host and port together
URL = os.environ.get("TRITON_GRPC_URL") or f"localhost:{os.environ.get('TRITON_GRPC_PORT') or '18001'}"


def connect() -> grpcclient.InferenceServerClient:
    client = grpcclient.InferenceServerClient(URL)
    try:
        ready = client.is_server_ready() and all(client.is_model_ready(m) for m in ("text_embed", "image_embed"))
    except Exception as exc:  # gRPC raises its own error type when nothing listens
        sys.exit(f"ERROR: Triton is not reachable at {URL} ({exc}); run `make serve` first.")
    if not ready:
        sys.exit(f"ERROR: Triton at {URL} is up but the ensembles are not ready.")
    return client


def _infer(client, model: str, name: str, items: list) -> np.ndarray:
    arr = np.array(items, dtype=np.object_).reshape(-1, 1)
    inp = grpcclient.InferInput(name, list(arr.shape), "BYTES")
    inp.set_data_from_numpy(arr)
    res = client.infer(model, [inp], outputs=[grpcclient.InferRequestedOutput("EMBEDDING")])
    return res.as_numpy("EMBEDDING")


def embed_texts(client, texts: list[str]) -> np.ndarray:
    return _infer(client, "text_embed", "TEXT", [t.encode("utf-8") for t in texts])


def embed_images(client, blobs: list[bytes]) -> np.ndarray:
    return _infer(client, "image_embed", "IMAGE", blobs)
