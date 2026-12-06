"""Open-loop replay: seeded traces of batch-one requests, scheduled arrivals and per-window statistics.

Stdlib only, so the CPU tests can drive it with a fake clock. `run_window` sends each request at its
scheduled time whatever the server is doing (no closed-loop workers), and records scheduled, dispatched
and completed times. `window_stats` turns those records into a pass / miss / client_limit verdict.
`next_rates` plans the rate ladder and the 5% bracket refinement; `batch_hist` and `diff_hist` read the
encoder's batch statistics so realised batch sizes can be reconciled with completed embeddings.
"""

import hashlib
import json
import random
import statistics
import threading
from dataclasses import dataclass

TEXT_BUCKETS = (16, 64, 128)  # framed token counts, BOS and EOS included
TARGET_P95_MS = {"text": 20.0, "image": 75.0}
START_RATE = {"text": 30.0, "image": 10.0}
LADDER_STEPS = 8  # start * 2**7 is the highest rate offered
FLOOR_STEPS = 3  # an arm that misses the start rate is probed at start / 2, / 4, / 8 before it is given no ceiling
TOLERANCE = 1.05  # refine each pass / miss bracket until miss / pass <= this
LAG_LIMIT_MS = 5.0  # p99 dispatch lag above this means the client, not the server, is the limit
BACKLOG_DRAIN_S = 1.0  # the last reply may trail the last scheduled arrival by at most this
DRAIN_TIMEOUT_S = 10.0  # requests still open this long after the last arrival count as timeouts
OVERLOAD_BACKLOG_S = 3.0  # a window stops sending once this many seconds of arrivals are still unanswered
SETTLE_QUIET_S = 3.0  # before each rate the server must execute nothing for this long
SETTLE_CAP_S = 180.0  # a backlog that has not cleared by then stops the run


@dataclass(frozen=True)
class Arrival:
    offset_s: float
    payload: int  # index into the payload table


def build_trace(rate: float, duration_s: float, seed: str, payload_buckets: list) -> list[Arrival]:
    """Poisson arrivals at `rate`/s over `duration_s`; payload ids are shuffled with equal counts per bucket.

    `payload_buckets[i]` is the bucket of payload i. The trace depends only on (rate, duration, seed), so
    both backends in a pair replay the same one.
    """
    rng = random.Random(f"{seed}:{rate!r}:{duration_s!r}")
    offsets, now = [], 0.0
    while True:
        now += rng.expovariate(rate)
        if now >= duration_s:
            break
        offsets.append(now)
    pools: dict = {}
    for payload, bucket in enumerate(payload_buckets):
        pools.setdefault(bucket, []).append(payload)
    per_bucket = len(offsets) // len(pools)
    if per_bucket == 0:
        raise ValueError(f"rate {rate} over {duration_s}s gives {len(offsets)} requests, fewer than {len(pools)} buckets")
    payloads = []
    for pool in pools.values():
        order = []
        while len(order) < per_bucket:  # every payload in the bucket is used as evenly as the count allows
            shuffled = pool[:]
            rng.shuffle(shuffled)
            order.extend(shuffled)
        payloads.extend(order[:per_bucket])
    rng.shuffle(payloads)
    return [Arrival(round(offset, 6), payload) for offset, payload in zip(offsets, payloads)]  # equal counts


def trace_hash(trace: list[Arrival]) -> str:
    """Hash of the request order, payload ids and offsets."""
    return hashlib.sha256(json.dumps([[a.offset_s, a.payload] for a in trace]).encode()).hexdigest()


def run_window(trace, submit, clock, sleep, drain_timeout_s: float = DRAIN_TIMEOUT_S, max_open: int | None = None) -> list[dict]:
    """Dispatch each arrival at its scheduled time; return one record per arrival.

    submit(payload, on_done) must return at once; on_done(error_or_None) is called when the reply is on the
    host. Times are seconds since the window started. A request with no reply by the drain timeout has
    completed=None and counts as a timeout. If more than `max_open` requests are unanswered the server is hopelessly
    behind: the rest of the trace is not sent (those records have skipped=True, completed=None), so a rate far above
    capacity leaves the server seconds of backlog, not minutes. The rate is a miss either way.
    """
    records = [{"scheduled": a.offset_s, "payload": a.payload, "dispatched": None, "completed": None,
                "error": None, "skipped": False} for a in trace]
    lock = threading.Lock()
    open_count = 0
    closed = False
    start = clock()

    def done(record, error):
        nonlocal open_count
        with lock:
            if not closed and record["completed"] is None:
                record["completed"] = clock() - start
                record["error"] = None if error is None else f"{type(error).__name__}: {error}"
                open_count -= 1

    for index, record in enumerate(records):
        while (wait := start + record["scheduled"] - clock()) > 0:
            sleep(min(wait, 0.001))
        with lock:
            overloaded = max_open is not None and open_count > max_open
        if overloaded:
            for rest in records[index:]:
                rest["skipped"], rest["dispatched"] = True, rest["scheduled"]
            break
        record["dispatched"] = clock() - start
        with lock:
            open_count += 1
        try:
            submit(record["payload"], lambda error=None, record=record: done(record, error))
        except Exception as exc:  # noqa: BLE001 - a failed send is an error record, not a crash
            done(record, exc)
    last = clock() - start
    while open_count and clock() - start - last < drain_timeout_s:
        sleep(0.005)
    with lock:
        closed = True  # a reply after the drain timeout stays a timeout; it must not change the saved record
    return records


def p95(values: list[float]) -> float:
    if len(values) < 2:
        return values[0]
    return statistics.quantiles(values, n=100, method="inclusive")[94]


def p99(values: list[float]) -> float:
    if len(values) < 2:
        return values[0]
    return statistics.quantiles(values, n=100, method="inclusive")[98]


def window_stats(records: list[dict], kind: str, payload_buckets: list) -> dict:
    """Verdict and numbers for one window. verdict: pass, miss or client_limit (withhold the rate)."""
    done = [r for r in records if r["completed"] is not None]
    ok = [r for r in done if r["error"] is None]
    latency_ms = [(r["completed"] - r["dispatched"]) * 1000 for r in ok]
    lag_ms = [(r["dispatched"] - r["scheduled"]) * 1000 for r in records]
    by_bucket: dict = {}
    for r in ok:
        by_bucket.setdefault(str(payload_buckets[r["payload"]]), []).append((r["completed"] - r["dispatched"]) * 1000)
    elapsed = max((r["completed"] for r in done), default=0.0)
    drain = elapsed - max(r["scheduled"] for r in records)
    stats = {
        "scheduled": len(records), "completed": len(ok), "errors": len(done) - len(ok),
        "timeouts": len(records) - len(done), "skipped": sum(1 for r in records if r.get("skipped")), "elapsed_s": round(elapsed, 3), "drain_s": round(drain, 3),
        "embeddings_per_s": round(len(ok) / elapsed, 2) if elapsed > 0 else 0.0,
        "p95_ms": round(p95(latency_ms), 3) if latency_ms else None,
        "p95_ms_by_bucket": {b: round(p95(v), 3) for b, v in sorted(by_bucket.items(), key=lambda kv: int(kv[0]) if kv[0].isdigit() else 0)},
        "counts_by_bucket": {b: len(v) for b, v in by_bucket.items()},
        "lag_p99_ms": round(p99(lag_ms), 3), "lag_max_ms": round(max(lag_ms), 3),
        "target_p95_ms": TARGET_P95_MS[kind],
    }
    if stats["lag_p99_ms"] > LAG_LIMIT_MS:
        stats["verdict"] = "client_limit"
    elif (stats["completed"] == stats["scheduled"] and drain <= BACKLOG_DRAIN_S
          and stats["p95_ms"] is not None and stats["p95_ms"] <= TARGET_P95_MS[kind]):
        stats["verdict"] = "pass"
    else:
        stats["verdict"] = "miss"
    return stats


def batch_hist(statistics_json: dict, model: str) -> dict[int, int]:
    """{batch size: execution count} from Triton's get_inference_statistics(..., as_json=True)."""
    entries = [m for m in statistics_json["model_stats"] if m["name"] == model]
    if len(entries) != 1:
        raise ValueError(f"expected one statistics entry for {model}, found {len(entries)}")
    return {int(b["batch_size"]): int(b["compute_infer"].get("count", 0)) for b in entries[0].get("batch_stats", [])}


def diff_hist(before: dict[int, int], after: dict[int, int]) -> dict[int, int]:
    delta = {size: after.get(size, 0) - before.get(size, 0) for size in set(before) | set(after)}
    if any(count < 0 for count in delta.values()):
        raise ValueError("batch statistics went backwards: the server restarted between snapshots")
    return {size: count for size, count in sorted(delta.items()) if count}


def reconcile(delta: dict[int, int], embeddings: int) -> bool:
    """Executions weighted by batch size must equal the embeddings the client received."""
    return sum(size * count for size, count in delta.items()) == embeddings


def settle(read_total, sleep, clock, quiet_s: float | None = None, cap_s: float | None = None) -> float:
    """Wait until the server has stopped executing the previous rate's requests; return the seconds waited.

    `read_total()` returns the encoder's cumulative embeddings executed. A rate far above capacity leaves a
    backlog that the server keeps working through after the client gave up, and the next rate would inherit
    it. The server is settled once the total is unchanged for `quiet_s`. Raises if it is still busy after
    `cap_s`, rather than measuring on top of a backlog.
    """
    quiet_s = SETTLE_QUIET_S if quiet_s is None else quiet_s
    cap_s = SETTLE_CAP_S if cap_s is None else cap_s
    start = clock()
    last, since = read_total(), clock()
    while clock() - since < quiet_s:
        if clock() - start > cap_s:
            raise RuntimeError(f"server still executing requests {cap_s:g}s after the previous rate; not measuring on a backlog")
        sleep(1.0)
        now = read_total()
        if now != last:
            last, since = now, clock()
    return clock() - start


def ladder(kind: str) -> list[float]:
    return [START_RATE[kind] * 2 ** k for k in range(LADDER_STEPS)]


def bracket(results: dict[float, str]) -> tuple:
    """(best passing rate, lowest missing rate, limit) from {rate: verdict}.

    A miss below the arm's lowest passing rate is a low-load latency effect (idle GPU clocks), not the arm's
    ceiling, so it does not cap the passes above it. Rates above the lowest remaining miss are ignored. `limit`
    is True when a client_limit verdict stops the arm: its ceiling is then only a bound.
    """
    lowest_pass = min((r for r, v in results.items() if v == "pass"), default=None)
    stop = [r for r, v in results.items() if v in ("miss", "client_limit") and (lowest_pass is None or r > lowest_pass)]
    first_stop = min(stop) if stop else None
    passes = [r for r, v in results.items() if v == "pass" and (first_stop is None or r < first_stop)]
    limit = first_stop is not None and results[first_stop] == "client_limit"
    return (max(passes) if passes else None), first_stop, limit


def next_rates(kind: str, arms: dict[str, dict[float, str]]) -> dict[str, list[float]]:
    """Rates each arm still has to run: the ladder up to both arms' first miss, then 5% bracket bisection.

    A rate above an arm's own first miss is not run on that arm (it is a known miss). Empty lists for every
    arm mean the sweep is complete. An arm that misses the start rate is probed downward by halving, down to
    start / 2**FLOOR_STEPS; if that misses too, the arm has no passing rate and the sweep for it is complete.
    """
    steps = ladder(kind)
    # every rate either arm has run is replayed on the other (the union), then each arm's own next step is added
    # (rates below the start rate are downward probes for an arm that failed the start rate; they are never
    # replayed on the other arm)
    wanted: set[float] = {rate for results in arms.values() for rate in results if rate >= START_RATE[kind]}
    probes: dict[str, set[float]] = {arm: set() for arm in arms}
    for arm, results in arms.items():
        best, miss, _ = bracket(results)
        if miss is None:
            measured = [r for r in results if r in steps]
            nxt = [r for r in steps if r > max(measured, default=0)]
            if nxt:
                wanted.add(nxt[0])
        elif best is not None and miss / best > TOLERANCE:
            wanted.add(round((best + miss) / 2, 1))
        elif best is None and min(results) == miss and miss > START_RATE[kind] / 2 ** FLOOR_STEPS:
            probes[arm].add(miss / 2)  # nothing passed yet: look below the lowest rate that was run
    # a rate the client could not drive on schedule is withheld, and so is everything above it, on both arms
    client_limited = [r for results in arms.values() for r, v in results.items() if v == "client_limit"]
    cap = min(client_limited, default=float("inf"))
    plan = {}
    for arm, results in arms.items():
        _, miss, _ = bracket(results)
        plan[arm] = sorted(r for r in wanted | probes[arm] if r not in results and r < cap and (miss is None or r < miss))
    return plan


def rate_name(rate: float) -> str:
    return f"{rate:g}"


def load_verdicts(kind_dir, arms=("native", "ort")) -> dict[str, dict[float, str]]:
    """{arm: {rate: verdict}} from the saved per-rate summaries under kind_dir/ARM/rate_RATE.json."""
    from pathlib import Path

    out: dict = {}
    for arm in arms:
        out[arm] = {}
        for path in sorted((Path(kind_dir) / arm).glob("rate_*.json")):
            if path.name.endswith(".raw.json"):
                continue
            data = json.loads(path.read_text())
            out[arm][float(data["rate"])] = data["stats"]["verdict"]
    return out


def shared_cap(by_arm: dict[str, dict[float, str]]) -> float:
    """The lowest rate any arm's client could not drive on schedule: no arm is measured at or above it."""
    return min((r for results in by_arm.values() for r, v in results.items() if v == "client_limit"), default=float("inf"))


def capped_bracket(kind_dir, arm: str) -> tuple:
    """`bracket` for one arm under the shared client-limit cap (the same cap `next_rates` withholds).

    A pass at or above the lowest client_limit rate of either arm is not reported: the other arm was never
    measured there. The cap enters the arm's results as a client_limit verdict, so the ceiling reads as a bound.
    """
    by_arm = load_verdicts(kind_dir)
    cap = shared_cap(by_arm)
    results = {r: v for r, v in by_arm[arm].items() if r < cap}
    if cap != float("inf"):
        results[cap] = "client_limit"
    return bracket(results)


def best_passing(kind_dir, arm: str) -> dict | None:
    """The saved summary of the highest passing rate for one arm under the shared cap, or None if nothing passed."""
    best, _, _ = capped_bracket(kind_dir, arm)
    if best is None:
        return None
    from pathlib import Path

    return json.loads((Path(kind_dir) / arm / f"rate_{rate_name(best)}.json").read_text())
