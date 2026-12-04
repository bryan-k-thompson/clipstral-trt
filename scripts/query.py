"""Text-to-image search through Triton: embed the sample images, then rank them for each query."""

import sys
import time

import numpy as np

import triton_io
from common import image_paths

DEFAULT_QUERIES = ["a cathedral at night", "un oiseau au bec coloré", "Brot im Ofen"]


def main(queries: list[str]) -> int:
    client = triton_io.connect()
    paths = image_paths()
    t0 = time.perf_counter()
    images = triton_io.embed_images(client, [p.read_bytes() for p in paths])
    print(f"indexed {len(paths)} images in {1000 * (time.perf_counter() - t0):.0f} ms")
    for q in queries:
        t0 = time.perf_counter()
        text = triton_io.embed_texts(client, [q])[0]
        ms = 1000 * (time.perf_counter() - t0)
        scores = images @ text
        best = np.argsort(-scores)[:3]
        hits = ", ".join(f"{paths[i].name} {scores[i]:.3f}" for i in best)
        print(f"{q!r} ({ms:.1f} ms): {hits}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:] or DEFAULT_QUERIES))
