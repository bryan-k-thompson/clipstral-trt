"""Triton end-to-end benchmark over gRPC: raw text / JPEG bytes in, embeddings out.

Default mode (cycle 1): batch 1/8/32 at concurrency 1, plus batch 1 at concurrency 8 to show the dynamic
batcher. Refuses to run unless results/parity.json says the parity check passed. Writes results/raw/triton.json.

`replay` mode (cycle 2): open-loop batch-one arrivals from a seeded trace, one rate at a time, through the
served encoder (`--arm native` is text_trt/image_trt, `--arm ort` is text_ort/image_ort):

    bench_triton.py replay --pair 1 --arm native --kind text

Each rate runs a warm-up window, drains, then a measured window, and saves its summary, raw timings and batch
histogram under results/cycle2/sweeps/pair1/text/native/. The arm keeps adding rates until `replay.next_rates`
(the ladder, then 5% bracket refinement over the union of both arms' rates) has nothing left for it.
"""

import argparse
import gzip
import json
import os
import sys
import threading
import time
from pathlib import Path

import replay
from common import (BATCHES, MODEL_DIR, RESULTS, TEXTS, VramSampler, get_logger, image_paths, parity_passed,
                    repeat_to, require_cuda, summarize, time_calls, write_json)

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


# ---- replay mode -------------------------------------------------------------------------------------

SWEEPS = RESULTS / "cycle2" / "sweeps"
ENSEMBLE = {"text": "text_embed", "image": "image_embed"}  # requests go through these (raw text / JPEG bytes in)
ENCODER = {"native": {"text": "text_trt", "image": "image_trt"}, "ort": {"text": "text_ort", "image": "image_ort"}}
PHRASES = ["a red bicycle", "the night skyline of a big city", "a bowl of ramen", "snow on a mountain",
           "an old wooden boat", "a lighthouse on a coast", "people crossing a street", "a field of lavender"]
PER_BUCKET = 8
WARMUP_S, MEASURE_S, CLIENTS = 15.0, 60.0, 4


def build_text_payloads(encode, frame, phrases=PHRASES, per_bucket=PER_BUCKET, buckets=replay.TEXT_BUCKETS):
    """Raw strings whose framed length (BOS and EOS included, as text_pre frames them) is exactly each bucket.

    encode(raw) -> token ids without special tokens; frame(ids, max_len) -> framed ids. Returns
    (texts, buckets) with per_bucket distinct strings per bucket; raises if a length cannot be built or checked.
    """
    texts, sizes = [], []
    for bucket in buckets:
        found = []
        for phrase in phrases:
            for repeat in range(1, 400):
                for extra in range(8):
                    raw = ((phrase + " ") * repeat + "a " * extra).strip()
                    ids = encode(raw)
                    if len(ids) == bucket - 2 and len(frame(ids, bucket)) == bucket and raw not in found:
                        found.append(raw)
                        break
                else:
                    continue
                break
            if len(found) == per_bucket:
                break
        if len(found) < per_bucket:
            raise RuntimeError(f"built {len(found)} of {per_bucket} strings with framed length {bucket}")
        texts += found
        sizes += [bucket] * per_bucket
    return texts, sizes


def load_payloads(kind: str):
    """(items, bucket label per item): framed-length text strings, or the 16 JPEG files."""
    if kind == "image":
        blobs = [p.read_bytes() for p in image_paths()]
        return blobs, ["jpeg"] * len(blobs)
    from tokenizers import Tokenizer

    import importlib.util
    tokenizer = Tokenizer.from_file(str(MODEL_DIR / "tokenizer.json"))
    spec = importlib.util.spec_from_file_location(
        "clipstral_text_pre", Path(__file__).resolve().parents[1] / "triton/model_repository/text_pre/1/model.py")
    text_pre = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(text_pre)
    return build_text_payloads(lambda raw: tokenizer.encode(raw, add_special_tokens=False).ids,
                               lambda ids, n: text_pre.frame_ids(ids, max_len=n))


def _gz_write(path: Path, data) -> None:
    """Write beside the final name and rename, so an interrupted write never leaves a partial file at `path`."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(f".{path.name}.tmp")
    try:
        with gzip.open(temp, "wt") as f:
            json.dump(data, f, separators=(",", ":"))
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)


def load_or_make_trace(kind_dir: Path, rate: float, seed: str, buckets: list, duration_s: float, tag: str):
    """The pair's shared trace for this rate: the first arm to need it writes it, the other replays it."""
    path = kind_dir / f"trace_{tag}_{replay.rate_name(rate)}.json.gz"
    trace = replay.build_trace(rate, duration_s, f"{seed}:{tag}", buckets)
    digest = replay.trace_hash(trace)
    if path.exists():
        with gzip.open(path, "rt") as f:
            saved = json.load(f)
        if saved["hash"] != digest:
            sys.exit(f"ERROR: saved trace {path} differs from the regenerated trace; refusing to mix traces")
    else:
        _gz_write(path, {"seed": seed, "tag": tag, "rate": rate, "duration_s": duration_s, "hash": digest,
                         "offsets_us": [round(a.offset_s * 1e6) for a in trace], "payloads": [a.payload for a in trace]})
    return trace, digest


def run_window(clients, ensemble, name, items, trace):
    """One open-loop window through the gRPC clients (round robin); returns the per-request records."""
    import triton_io

    counter = [0]

    def submit(payload, on_done):
        client = clients[counter[0] % len(clients)]
        counter[0] += 1
        triton_io.infer_async(client, ensemble, name, items[payload], on_done)

    max_open = max(30, round(replay.OVERLOAD_BACKLOG_S * len(trace) / trace[-1].offset_s)) if trace else None
    return replay.run_window(trace, submit, time.perf_counter, time.sleep, max_open=max_open)


def run_rate(clients, arm: str, kind: str, rate: float, kind_dir: Path, seed: str, items, buckets) -> dict:
    import triton_io

    # requests enter the ensemble; batch statistics are read from the arm's encoder behind it
    model, name = ENCODER[arm][kind], {"text": "TEXT", "image": "IMAGE"}[kind]
    ensemble = ENSEMBLE[kind]
    def executed():  # embeddings the encoder has run so far
        return sum(size * count for size, count in replay.batch_hist(triton_io.batch_stats(clients[0], model), model).items())

    settled_s = replay.settle(executed, time.sleep, time.monotonic)
    log.info("%s %s %s/s: server idle after %.1f s", arm, kind, rate, settled_s)
    warm, _ = load_or_make_trace(kind_dir, rate, seed, buckets, WARMUP_S, "warm")
    warm_records = run_window(clients, ensemble, name, items, warm)
    warm_stats = replay.window_stats(warm_records, kind, buckets)
    # a warm-up that timed out leaves requests in flight: measure only once the server has executed nothing for the
    # quiet period (the same check as before the warm-up), so the baseline below is not read mid-drain
    replay.settle(executed, time.sleep, time.monotonic)
    trace, digest = load_or_make_trace(kind_dir, rate, seed, buckets, MEASURE_S, "measure")
    before = replay.batch_hist(triton_io.batch_stats(clients[0], model), model)
    with VramSampler() as vram:
        records = run_window(clients, ensemble, name, items, trace)
        peak = vram.peak
    after = replay.batch_hist(triton_io.batch_stats(clients[0], model), model)
    stats = replay.window_stats(records, kind, buckets)
    delta = replay.diff_hist(before, after)
    stats["batch_counts"] = {str(k): v for k, v in delta.items()}
    stats["batch_reconciled"] = replay.reconcile(delta, stats["completed"])
    if not stats["batch_reconciled"]:
        # executions do not account for the embeddings the client got: do not trust this point
        stats["verdict"] = "miss" if stats["verdict"] == "pass" else stats["verdict"]
        stats["note"] = "batch statistics do not reconcile with completed embeddings"
    if stats["errors"]:
        log.error("%s %s %s/s: %d of %d requests failed, first: %s", arm, kind, rate, stats["errors"],
                  stats["scheduled"], next(r["error"] for r in records if r["error"]))
    summary = {"arm": arm, "kind": kind, "model": model, "ensemble": ensemble, "rate": rate, "trace_hash": digest, "seed": seed,
               "settled_s": round(settled_s, 1), "warmup_verdict": warm_stats["verdict"],"vram_peak_mib": peak, "stats": stats}
    arm_dir = kind_dir / arm
    _gz_write(arm_dir / f"rate_{replay.rate_name(rate)}.raw.json.gz", {
        "scheduled_us": [round(r["scheduled"] * 1e6) for r in records],
        "dispatched_us": [round(r["dispatched"] * 1e6) for r in records],
        "completed_us": [None if r["completed"] is None else round(r["completed"] * 1e6) for r in records],
        "payloads": [r["payload"] for r in records],
        "errors": [r["error"] for r in records if r["error"]]})
    write_json(arm_dir / f"rate_{replay.rate_name(rate)}.json", summary)
    log.info("%s %s %s/s: %s p95 %s ms (target %s), %s/s, lag p99 %s ms", arm, kind, rate, stats["verdict"],
             stats["p95_ms"], stats["target_p95_ms"], stats["embeddings_per_s"], stats["lag_p99_ms"])
    return summary


def replay_main(argv) -> int:
    parser = argparse.ArgumentParser(prog="bench_triton.py replay", description=__doc__)
    parser.add_argument("--pair", type=int, required=True)
    parser.add_argument("--arm", choices=sorted(ENCODER), required=True)
    parser.add_argument("--kind", choices=("text", "image"), required=True)
    parser.add_argument("--root", type=Path, default=SWEEPS)
    parser.add_argument("--rates", help="diagnostic: run exactly these comma-separated rates, with no planning")
    args = parser.parse_args(argv)
    require_cuda()
    import triton_io

    clients = [triton_io.connect() for _ in range(CLIENTS)]
    items, buckets = load_payloads(args.kind)
    kind_dir = args.root / f"pair{args.pair}" / args.kind
    seed = f"clipstral-cycle2:pair{args.pair}:{args.kind}"
    if args.rates:  # a fixed list for diagnostics; it never decides what a sweep runs next
        for rate in (float(r) for r in args.rates.split(",")):
            run_rate(clients, args.arm, args.kind, rate, kind_dir, seed, items, buckets)
        return 0
    for _ in range(60):  # a sweep is far shorter; the cap only stops a planning bug from running for ever
        verdicts = replay.load_verdicts(kind_dir)
        plan = replay.next_rates(args.kind, verdicts)[args.arm]
        if not plan:
            log.info("%s %s pair %d: nothing left to run for this arm", args.arm, args.kind, args.pair)
            return 0
        run_rate(clients, args.arm, args.kind, plan[0], kind_dir, seed, items, buckets)
    log.error("rate planning did not finish in 60 steps")
    return 1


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
    sys.exit(replay_main(sys.argv[2:]) if sys.argv[1:2] == ["replay"] else main())
