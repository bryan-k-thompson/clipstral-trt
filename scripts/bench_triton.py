"""Triton end-to-end benchmark over gRPC: raw text / JPEG bytes in, embeddings out.

Batch 1/8/32 at concurrency 1, plus batch 1 at concurrency 8 to show the dynamic batcher.
Refuses to run unless results/parity.json says the parity check passed. Writes results/raw/triton.json.
"""

import sys
import threading
import time

from common import (BATCHES, RESULTS, TEXTS, VramSampler, get_logger, image_paths, parity_passed, repeat_to,
                    require_cuda, summarize, time_calls, write_json)

log = get_logger("bench_triton")
CONCURRENCY = 8
PER_WORKER = 40


def concurrent(make_call, workers: int = CONCURRENCY, per_worker: int = PER_WORKER) -> dict:
    """Run make_call()() from `workers` threads at once; throughput is total items over wall time."""
    lat: list[float] = []
    errors: list[BaseException] = []
    lock = threading.Lock()

    def worker():
        try:
            fn = make_call()
            fn()  # warm-up
            mine = time_calls(fn, warmup=0, iters=per_worker)
        except BaseException as exc:  # noqa: BLE001 - incl. SystemExit from connect(); re-raised below
            with lock:
                errors.append(exc)
            return
        with lock:
            lat.extend(mine)

    threads = [threading.Thread(target=worker) for _ in range(workers)]
    t0 = time.perf_counter()
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    wall = time.perf_counter() - t0
    if errors:
        raise RuntimeError(f"{len(errors)} of {workers} workers failed; first: {errors[0]!r}")
    row = summarize(lat, 1)
    row["items_per_s"] = round(len(lat) / wall, 1)  # includes warm-ups' small share of wall time
    row["concurrency"] = workers
    return row


def main() -> int:
    if not parity_passed():
        sys.exit("ERROR: results/parity.json is missing or failed; run `make parity` first. Not benchmarking.")
    require_cuda()
    import triton_io

    idle_file = RESULTS / "raw" / "triton_idle_mib.txt"
    if not idle_file.exists():
        sys.exit("ERROR: results/raw/triton_idle_mib.txt missing; start Triton with `make serve`.")
    idle = int(idle_file.read_text().strip())
    client = triton_io.connect()
    jpegs = [p.read_bytes() for p in image_paths()]
    out = {"text": {"e2e": []}, "image": {"e2e": []}}
    with VramSampler() as vram:
        for n in BATCHES:
            texts, blobs = repeat_to(TEXTS, n), repeat_to(jpegs, n)
            for modality, fn in (("text", lambda: triton_io.embed_texts(client, texts)),
                                 ("image", lambda: triton_io.embed_images(client, blobs))):
                row = summarize(time_calls(fn), n)
                row["concurrency"] = 1
                out[modality]["e2e"].append(row)
                log.info("%s e2e %s", modality, row)
        for modality in ("text", "image"):
            def make_call(modality=modality):
                c = triton_io.connect()
                if modality == "text":
                    return lambda: triton_io.embed_texts(c, TEXTS[:1])
                return lambda: triton_io.embed_images(c, jpegs[:1])
            row = concurrent(make_call)
            out[modality]["e2e"].append(row)
            log.info("%s e2e concurrency %d %s", modality, CONCURRENCY, row)
    out["vram_mib"] = vram.peak - idle
    out["vram_idle_mib"] = idle
    log.info("Triton VRAM above pre-start idle (nvidia-smi peak): %d MiB", out["vram_mib"])
    write_json(RESULTS / "raw" / "triton.json", out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
