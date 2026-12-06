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


def infer_async(client, model: str, name: str, item, on_done) -> None:
    """Send one raw item without waiting; on_done(None) on success, on_done(error) on failure.

    Returns as soon as the request is queued on the gRPC channel. The reply is converted to a host numpy
    array before on_done runs, so completion time includes the device-to-host copy and deserialisation.
    """
    arr = np.array([item], dtype=np.object_).reshape(-1, 1)
    inp = grpcclient.InferInput(name, list(arr.shape), "BYTES")
    inp.set_data_from_numpy(arr)

    def callback(result, error):
        if error is not None:
            on_done(error)
            return
        try:
            embedding = result.as_numpy("EMBEDDING")
            if embedding is None or not np.isfinite(embedding).all():
                raise ValueError("missing or non-finite embedding")
        except Exception as exc:  # noqa: BLE001 - reported as a request error
            on_done(exc)
            return
        on_done(None)

    client.async_infer(model, [inp], callback, outputs=[grpcclient.InferRequestedOutput("EMBEDDING")])


def batch_stats(client, model: str) -> dict:
    """Triton's inference statistics for one model as JSON (the per-batch-size execution counts)."""
    return client.get_inference_statistics(model_name=model, as_json=True)


def embed_texts(client, texts: list[str]) -> np.ndarray:
    return _infer(client, "text_embed", "TEXT", [t.encode("utf-8") for t in texts])


def embed_images(client, blobs: list[bytes]) -> np.ndarray:
    return _infer(client, "image_embed", "IMAGE", blobs)
