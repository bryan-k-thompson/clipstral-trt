"""CPU-only checks for the open-loop replay: traces, lateness, drops, per-bucket p95, batch counts, rate planning."""

import heapq
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import bench_triton  # noqa: E402
import replay  # noqa: E402

BUCKETS = [16, 16, 64, 64, 128, 128]


class FakeClock:
    """Time moves only through sleep(); replies fire at their due time while it advances."""

    def __init__(self):
        self.now = 0.0
        self.pending = []  # heap of (due, seq, callback)
        self.seq = 0

    def clock(self):
        return self.now

    def reply_in(self, delay, callback, error=None):
        self.seq += 1
        heapq.heappush(self.pending, (self.now + delay, self.seq, lambda: callback(error)))

    def sleep(self, seconds):
        target = self.now + seconds
        while self.pending and self.pending[0][0] <= target:
            due, _, fire = heapq.heappop(self.pending)
            self.now = max(self.now, due)
            fire()
        self.now = target


def run(trace, latency_s, error_for=lambda payload: None, drop=lambda payload: False, submit_cost_s=0.0, fake=None):
    fake = fake or FakeClock()

    def submit(payload, on_done):
        fake.now += submit_cost_s  # a slow client spends time before the request leaves
        if not drop(payload):
            fake.reply_in(latency_s(payload) if callable(latency_s) else latency_s, on_done, error_for(payload))

    return replay.run_window(trace, submit, fake.clock, fake.sleep, drain_timeout_s=2.0)


def test_same_inputs_give_the_same_trace_and_hash():
    a = replay.build_trace(40.0, 10.0, "s", BUCKETS)
    b = replay.build_trace(40.0, 10.0, "s", BUCKETS)
    assert a == b and replay.trace_hash(a) == replay.trace_hash(b)
    assert replay.trace_hash(replay.build_trace(40.0, 10.0, "other", BUCKETS)) != replay.trace_hash(a)
    assert replay.trace_hash(replay.build_trace(41.0, 10.0, "s", BUCKETS)) != replay.trace_hash(a)


def test_trace_hash_covers_order_payloads_and_offsets():
    trace = replay.build_trace(40.0, 10.0, "s", BUCKETS)
    base = replay.trace_hash(trace)
    assert replay.trace_hash(trace[::-1]) != base
    assert replay.trace_hash([replay.Arrival(trace[0].offset_s + 0.001, trace[0].payload), *trace[1:]]) != base
    swapped = replay.Arrival(trace[0].offset_s, (trace[0].payload + 1) % len(BUCKETS))
    assert replay.trace_hash([swapped, *trace[1:]]) != base


def test_trace_has_equal_requests_per_bucket_and_sorted_offsets_inside_the_window():
    trace = replay.build_trace(60.0, 10.0, "s", BUCKETS)
    counts = {b: sum(BUCKETS[a.payload] == b for a in trace) for b in set(BUCKETS)}
    assert len(set(counts.values())) == 1 and sum(counts.values()) == len(trace)
    offsets = [a.offset_s for a in trace]
    assert offsets == sorted(offsets) and 0 < offsets[0] and offsets[-1] < 10.0
    assert len(trace) > 450  # about 600 expected at 60/s; a trace that is too short would hide a rate bug


def test_trace_refuses_a_rate_with_fewer_requests_than_buckets():
    with pytest.raises(ValueError):
        replay.build_trace(0.1, 1.0, "s", BUCKETS)


def test_window_dispatches_on_schedule_and_records_the_three_times():
    trace = replay.build_trace(20.0, 5.0, "s", BUCKETS)
    records = run(trace, 0.004)
    assert [r["scheduled"] for r in records] == [a.offset_s for a in trace]
    assert all(r["dispatched"] - r["scheduled"] < 0.0015 for r in records)
    assert all(abs((r["completed"] - r["dispatched"]) - 0.004) < 0.0015 for r in records)
    stats = replay.window_stats(records, "text", BUCKETS)
    assert stats["verdict"] == "pass" and stats["completed"] == stats["scheduled"] == len(trace)


def test_open_loop_slow_replies_do_not_delay_later_arrivals():
    trace = replay.build_trace(20.0, 5.0, "s", BUCKETS)
    records = run(trace, 0.5)  # every reply takes 500 ms, ten requests are open at once
    assert all(r["dispatched"] - r["scheduled"] < 0.0015 for r in records)


def test_slow_client_is_flagged_as_a_client_limit_not_a_pass_or_miss():
    trace = replay.build_trace(50.0, 5.0, "s", BUCKETS)
    records = run(trace, 0.004, submit_cost_s=0.030)  # each send takes longer than the 20 ms spacing
    stats = replay.window_stats(records, "text", BUCKETS)
    assert stats["lag_p99_ms"] > replay.LAG_LIMIT_MS
    assert stats["verdict"] == "client_limit"


def test_dropped_requests_are_timeouts_and_never_pass():
    trace = replay.build_trace(20.0, 5.0, "s", BUCKETS)
    records = run(trace, 0.004, drop=lambda payload: payload == 0)
    stats = replay.window_stats(records, "text", BUCKETS)
    assert stats["timeouts"] > 0 and stats["completed"] + stats["timeouts"] == stats["scheduled"]
    assert stats["verdict"] == "miss"


def test_late_reply_after_the_drain_timeout_does_not_rewrite_the_record():
    fake = FakeClock()
    trace = [replay.Arrival(0.1, 0)]
    records = run(trace, 30.0, fake=fake)  # reply due long after the 2 s drain timeout
    fake.sleep(60.0)
    assert records[0]["completed"] is None


def test_any_error_is_a_miss_even_when_p95_is_fine():
    trace = replay.build_trace(20.0, 5.0, "s", BUCKETS)
    records = run(trace, 0.004, error_for=lambda payload: RuntimeError("boom") if payload == 1 else None)
    stats = replay.window_stats(records, "text", BUCKETS)
    assert stats["errors"] > 0 and stats["verdict"] == "miss"


def test_backlog_that_drains_late_is_a_miss():
    trace = replay.build_trace(20.0, 5.0, "s", BUCKETS)
    records = run(trace, lambda payload: 3.0 if payload == 5 else 0.004)  # one reply trails the last arrival
    stats = replay.window_stats(records, "text", BUCKETS)
    assert stats["verdict"] == "miss"


def test_a_reply_trailing_the_last_arrival_by_more_than_a_second_is_a_miss_even_with_a_good_p95():
    trace = replay.build_trace(20.0, 5.0, "s", BUCKETS)
    records = [{"scheduled": a.offset_s, "payload": a.payload, "dispatched": a.offset_s,
                "completed": a.offset_s + 0.004, "error": None} for a in trace]
    assert replay.window_stats(records, "text", BUCKETS)["verdict"] == "pass"
    records[-1]["completed"] = records[-1]["scheduled"] + 1.5  # one late reply: p95 stays tiny, the drain is 1.5 s
    stats = replay.window_stats(records, "text", BUCKETS)
    assert stats["drain_s"] == pytest.approx(1.5, abs=0.01) and stats["verdict"] == "miss"


def test_p95_threshold_is_inclusive_and_per_bucket_values_are_kept():
    trace = replay.build_trace(100.0, 5.0, "s", BUCKETS)
    latency = {16: 0.005, 64: 0.010, 128: 0.019}
    records = run(trace, lambda payload: latency[BUCKETS[payload]])
    stats = replay.window_stats(records, "text", BUCKETS)
    assert stats["p95_ms_by_bucket"]["16"] == pytest.approx(5.0, abs=1.5)
    assert stats["p95_ms_by_bucket"]["64"] == pytest.approx(10.0, abs=1.5)
    assert stats["p95_ms_by_bucket"]["128"] == pytest.approx(19.0, abs=1.5)
    assert stats["verdict"] == "pass" and stats["p95_ms"] <= 20.0
    slower = run(trace, lambda payload: 0.021)
    assert replay.window_stats(slower, "text", BUCKETS)["verdict"] == "miss"
    assert replay.window_stats(slower, "image", BUCKETS)["verdict"] == "pass"  # the image target is 75 ms


def test_throughput_is_completions_over_elapsed_including_the_drain():
    trace = [replay.Arrival(1.0, 0), replay.Arrival(2.0, 1)]
    records = run(trace, 0.5)
    stats = replay.window_stats(records, "text", BUCKETS)
    assert stats["elapsed_s"] == pytest.approx(2.5, abs=0.01)
    assert stats["embeddings_per_s"] == pytest.approx(2 / 2.5, abs=0.01)


def test_batch_histogram_delta_and_reconciliation():
    def stats_json(counts):
        return {"model_stats": [{"name": "text_trt", "batch_stats": [
            {"batch_size": str(size), "compute_infer": {"count": str(count)}} for size, count in counts.items()]},
            {"name": "text_embed", "batch_stats": []}]}

    before = replay.batch_hist(stats_json({1: 10, 4: 2}), "text_trt")
    after = replay.batch_hist(stats_json({1: 15, 4: 2, 8: 3}), "text_trt")
    delta = replay.diff_hist(before, after)
    assert delta == {1: 5, 8: 3}
    assert replay.reconcile(delta, 5 + 24) and not replay.reconcile(delta, 28)
    with pytest.raises(ValueError):
        replay.diff_hist(after, before)  # counters went backwards: the server restarted
    with pytest.raises(ValueError):
        replay.batch_hist(stats_json({1: 1}), "missing_model")


def test_ladder_starts_at_the_planned_rates_and_doubles():
    assert replay.ladder("text")[:4] == [30.0, 60.0, 120.0, 240.0]
    assert replay.ladder("image")[:3] == [10.0, 20.0, 40.0]


def test_bracket_ignores_rates_above_the_first_miss_and_flags_client_limits():
    assert replay.bracket({30: "pass", 60: "pass", 120: "miss", 240: "pass"}) == (60, 120, False)
    assert replay.bracket({30: "pass", 60: "client_limit"}) == (30, 60, True)
    assert replay.bracket({30: "miss"}) == (None, 30, False)
    assert replay.bracket({}) == (None, None, False)


def test_planning_climbs_the_ladder_until_each_arm_misses():
    assert replay.next_rates("text", {"native": {}, "ort": {}}) == {"native": [30.0], "ort": [30.0]}
    arms = {"native": {30.0: "pass", 60.0: "pass"}, "ort": {30.0: "pass", 60.0: "miss"}}
    plan = replay.next_rates("text", arms)
    assert plan["native"] == [45.0, 120.0] and plan["ort"] == [45.0]


def test_planning_refines_each_bracket_to_five_percent_over_the_union_of_rates():
    arms = {"native": {30.0: "pass", 60.0: "pass", 120.0: "miss"}, "ort": {30.0: "pass", 60.0: "pass", 120.0: "miss"}}
    seen = {}
    for _ in range(20):
        plan = replay.next_rates("text", arms)
        if not any(plan.values()):
            break
        for arm, rates in plan.items():
            if rates:
                seen.setdefault(arm, []).append(rates[0])
                arms[arm][rates[0]] = "pass" if rates[0] <= 100 else "miss"  # true ceiling: 100/s
    best = {arm: replay.bracket(r) for arm, r in arms.items()}
    for arm, (passing, miss, _) in best.items():
        assert passing <= 100 < miss and miss / passing <= replay.TOLERANCE
    assert seen["native"] == seen["ort"]  # identical rates on both arms


def test_planning_runs_the_other_arms_refined_rates_below_this_arms_own_miss():
    arms = {"native": {30.0: "pass", 60.0: "pass", 90.0: "pass", 120.0: "miss"},
            "ort": {30.0: "pass", 60.0: "pass", 120.0: "pass", 240.0: "miss"}}
    plan = replay.next_rates("text", arms)
    assert 90.0 in plan["ort"] and 90.0 not in plan["native"]
    assert all(rate < 120.0 for rate in plan["native"])  # never above an arm's own miss


def test_an_arm_that_misses_the_start_rate_is_probed_downward_then_ends_without_a_ceiling():
    arms = {"native": {30.0: "pass", 60.0: "miss"}, "ort": {30.0: "miss"}}
    plan = replay.next_rates("text", arms)
    assert plan["ort"] == [15.0] and plan["native"] == [45.0]  # native never runs ORT's downward probes; it refines 30-60
    arms["ort"][15.0] = "miss"
    assert replay.next_rates("text", arms)["ort"] == [7.5]
    arms["ort"][7.5] = "miss"
    assert replay.next_rates("text", arms)["ort"] == [3.75]
    arms["ort"][3.75] = "miss"
    assert replay.next_rates("text", arms)["ort"] == [] and replay.bracket(arms["ort"])[0] is None


def test_a_miss_below_an_arms_lowest_pass_is_low_load_latency_and_does_not_cap_it():
    results = {3.75: "miss", 30.0: "pass", 60.0: "pass", 120.0: "miss"}
    assert replay.bracket(results) == (60.0, 120.0, False)
    assert replay.bracket({3.75: "miss", 7.5: "miss"}) == (None, 3.75, False)  # with no pass the lowest miss still stops it
    assert replay.bracket({30.0: "pass", 60.0: "client_limit"}) == (30.0, 60.0, True)


def test_downward_probes_are_not_replayed_on_an_arm_that_passed_the_start_rate():
    arms = {"native": {30.0: "pass"}, "ort": {30.0: "miss", 15.0: "miss", 7.5: "miss"}}
    assert replay.next_rates("text", arms)["native"] == [60.0]


def test_downward_probe_hands_over_to_five_percent_refinement_once_a_rate_passes():
    arms = {"native": {30.0: "pass", 60.0: "miss"}, "ort": {30.0: "miss", 15.0: "pass"}}
    assert 22.5 in replay.next_rates("text", arms)["ort"]


def test_client_limit_rate_is_withheld_from_both_pass_and_miss_but_stops_the_arm():
    arms = {"native": {30.0: "pass", 60.0: "client_limit"}, "ort": {30.0: "pass"}}
    plan = replay.next_rates("text", arms)
    assert 60.0 not in plan["native"] and all(rate < 60.0 for rate in plan["ort"])


def test_verdicts_and_best_passing_are_read_back_from_saved_summaries(tmp_path):
    for arm, rates in {"native": {30.0: "pass", 60.0: "miss"}, "ort": {30.0: "miss"}}.items():
        for rate, verdict in rates.items():
            path = tmp_path / arm / f"rate_{replay.rate_name(rate)}.json"
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps({"rate": rate, "stats": {"verdict": verdict, "embeddings_per_s": rate}}))
        (tmp_path / arm / "rate_999.raw.json.gz").write_bytes(b"not json")  # raw timings are not summaries
    assert replay.load_verdicts(tmp_path) == {"native": {30.0: "pass", 60.0: "miss"}, "ort": {30.0: "miss"}}
    assert replay.best_passing(tmp_path, "native")["rate"] == 30.0
    assert replay.best_passing(tmp_path, "ort") is None


def test_a_pass_above_the_other_arms_client_limit_is_not_reported_as_a_ceiling(tmp_path):
    runs = {"ort": {30.0: "pass", 60.0: "client_limit"}, "native": {30.0: "pass", 90.0: "pass", 120.0: "miss"}}
    for arm, rates in runs.items():
        for rate, verdict in rates.items():
            path = tmp_path / arm / f"rate_{replay.rate_name(rate)}.json"
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps({"rate": rate, "stats": {"verdict": verdict, "embeddings_per_s": rate}}))
    assert replay.best_passing(tmp_path, "native")["rate"] == 30.0  # ORT was never measured at 90
    assert replay.capped_bracket(tmp_path, "native") == (30.0, 60.0, True)  # a bound, not a bracketed ceiling
    assert replay.best_passing(tmp_path, "ort")["rate"] == 30.0


def test_text_payloads_have_exactly_the_framed_lengths_and_are_distinct():
    def encode(raw):
        return list(range(len(raw.split())))

    def frame(ids, max_len):
        return [0, *ids[: max_len - 2], 1]

    texts, buckets = bench_triton.build_text_payloads(encode, frame, per_bucket=3)
    assert buckets == [16] * 3 + [64] * 3 + [128] * 3 and len(set(texts)) == 9
    for text, bucket in zip(texts, buckets):
        assert len(frame(encode(text), bucket)) == bucket and len(encode(text)) == bucket - 2
    with pytest.raises(RuntimeError):
        bench_triton.build_text_payloads(encode, frame, phrases=["only"], per_bucket=1000)


def test_replay_mode_is_a_subcommand_and_cycle1_default_is_unchanged():
    source = (Path(bench_triton.__file__)).read_text()
    assert 'sys.argv[1:2] == ["replay"]' in source
    assert callable(bench_triton.main) and callable(bench_triton.replay_main)


def test_a_pair_shares_one_saved_trace_and_a_changed_one_is_refused(tmp_path):
    first, digest = bench_triton.load_or_make_trace(tmp_path, 40.0, "s", BUCKETS, 5.0, "measure")
    second, again = bench_triton.load_or_make_trace(tmp_path, 40.0, "s", BUCKETS, 5.0, "measure")
    assert first == second and digest == again
    saved = tmp_path / "trace_measure_40.json.gz"
    assert saved.is_file()
    import gzip
    data = json.loads(gzip.open(saved, "rt").read())
    assert data["hash"] == digest and len(data["offsets_us"]) == len(first) == len(data["payloads"])
    data["hash"] = "0" * 64
    with gzip.open(saved, "wt") as f:
        json.dump(data, f)
    with pytest.raises(SystemExit):
        bench_triton.load_or_make_trace(tmp_path, 40.0, "s", BUCKETS, 5.0, "measure")


def test_an_interrupted_trace_or_raw_write_leaves_nothing_at_the_final_path(tmp_path):
    final = tmp_path / "kind" / "trace_measure_40.json.gz"

    class Boom:  # json cannot serialise it, so the write fails part way through
        pass

    with pytest.raises(TypeError):
        bench_triton._gz_write(final, {"hash": "x", "payloads": [Boom()]})
    assert not final.exists() and list(final.parent.iterdir()) == []  # no partial file, no stray temp file
    bench_triton._gz_write(final, {"hash": "x"})
    assert final.exists() and list(final.parent.iterdir()) == [final]


def test_a_summary_write_that_fails_leaves_the_old_summary_untouched(tmp_path, monkeypatch):
    import common

    target = tmp_path / "rate_30.json"
    common.write_json(target, {"v": 1})
    real = Path.write_text

    def dies_half_way(self, text, *args, **kwargs):  # the disk fills up after half the text
        real(self, text[: len(text) // 2], *args, **kwargs)
        raise OSError("no space left on device")

    monkeypatch.setattr(Path, "write_text", dies_half_way)
    with pytest.raises(OSError):
        common.write_json(target, {"v": 2, "padding": "x" * 100})
    monkeypatch.undo()
    assert json.loads(target.read_text()) == {"v": 1} and [p.name for p in tmp_path.iterdir()] == ["rate_30.json"]


def test_requests_go_through_the_ensemble_and_batch_statistics_come_from_the_encoder(tmp_path, monkeypatch):
    import sys
    import types

    sent, asked = [], []
    served = {"n": 0}

    def infer_async(client, model, name, item, on_done):
        sent.append((model, name))
        served["n"] += 1
        on_done(None)

    def batch_stats(client, model):
        asked.append(model)
        return {"model_stats": [{"name": model, "batch_stats": [
            {"batch_size": "1", "compute_infer": {"count": str(served["n"])}}]}]}

    fake = types.SimpleNamespace(infer_async=infer_async, batch_stats=batch_stats)
    monkeypatch.setitem(sys.modules, "triton_io", fake)
    monkeypatch.setattr(bench_triton, "WARMUP_S", 0.3)
    monkeypatch.setattr(bench_triton, "MEASURE_S", 0.5)
    monkeypatch.setattr(replay, "SETTLE_QUIET_S", 0.0)

    class NoGpu:
        peak = 0

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

    monkeypatch.setattr(bench_triton, "VramSampler", NoGpu)
    for arm, encoder in (("native", "text_trt"), ("ort", "text_ort")):
        sent.clear(), asked.clear()
        summary = bench_triton.run_rate(["c"], arm, "text", 60.0, tmp_path, "s", ["a", "b", "c"], [16, 64, 128])
        assert {model for model, _ in sent} == {"text_embed"} and {name for _, name in sent} == {"TEXT"}
        assert set(asked) == {encoder}
        assert summary["model"] == encoder and summary["stats"]["batch_reconciled"] is True
        assert summary["stats"]["completed"] > 0 and summary["stats"]["errors"] == 0


def test_error_records_keep_the_exception_text():
    class Silent(Exception):
        def __repr__(self):
            return "Silent()"  # like tritonclient's exception, whose repr hides the message

    trace = replay.build_trace(30.0, 2.0, "s", BUCKETS)
    records = run(trace, 0.004, error_for=lambda payload: Silent("model not found"))
    assert all("model not found" in r["error"] for r in records)


class SettleClock:
    """A fake clock whose sleep advances it; `busy_until` is the time the server stops executing."""

    def __init__(self, busy_until):
        self.now, self.busy_until = 0.0, busy_until

    def clock(self):
        return self.now

    def sleep(self, seconds):
        self.now += seconds

    def total(self):  # embeddings executed so far: grows while the server is busy
        return int(min(self.now, self.busy_until) * 10)


def test_settle_returns_once_the_server_has_been_quiet_for_the_quiet_period():
    fake = SettleClock(busy_until=20.0)
    waited = replay.settle(fake.total, fake.sleep, fake.clock, quiet_s=3.0, cap_s=100.0)
    assert 22.0 <= waited <= 25.0  # the backlog ends at 20 s, then 3 s of silence


def test_settle_on_an_idle_server_waits_only_the_quiet_period():
    fake = SettleClock(busy_until=0.0)
    assert replay.settle(fake.total, fake.sleep, fake.clock, quiet_s=3.0, cap_s=100.0) <= 4.0


def test_settle_raises_when_the_backlog_does_not_clear_within_the_cap():
    fake = SettleClock(busy_until=1e9)
    with pytest.raises(RuntimeError, match="not measuring on a backlog"):
        replay.settle(fake.total, fake.sleep, fake.clock, quiet_s=3.0, cap_s=30.0)


def test_each_rate_waits_for_the_server_to_settle_before_it_warms_up_and_again_before_it_measures(tmp_path, monkeypatch):
    import sys
    import types

    events = []
    fake = types.SimpleNamespace(
        infer_async=lambda client, model, name, item, on_done: (events.append("request"), on_done(None)),
        batch_stats=lambda client, model: {"model_stats": [{"name": model, "batch_stats": []}]})
    monkeypatch.setitem(sys.modules, "triton_io", fake)
    monkeypatch.setattr(bench_triton, "WARMUP_S", 0.2)
    monkeypatch.setattr(bench_triton, "MEASURE_S", 0.2)
    monkeypatch.setattr(replay, "settle", lambda *a, **k: events.append("settle") or 7.5)

    class NoGpu:
        peak = 0

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

    monkeypatch.setattr(bench_triton, "VramSampler", NoGpu)
    summary = bench_triton.run_rate(["c"], "native", "text", 60.0, tmp_path, "s", ["a", "b", "c"], [16, 64, 128])
    # settle, warm-up requests, settle again (a timed-out warm-up leaves requests in flight), measured requests
    first_request = events.index("request")
    last_request = len(events) - 1 - events[::-1].index("request")
    assert events[0] == "settle" and events.count("settle") == 2
    middle = [i for i, e in enumerate(events) if e == "settle"][1]
    assert first_request < middle < last_request
    assert summary["settled_s"] == 7.5


def test_a_window_stops_sending_once_the_server_is_hopelessly_behind():
    trace = replay.build_trace(100.0, 10.0, "s", BUCKETS)  # about 1000 requests
    fake = FakeClock()
    sent = []

    def submit(payload, on_done):
        sent.append(payload)  # nothing ever replies

    records = replay.run_window(trace, submit, fake.clock, fake.sleep, drain_timeout_s=2.0, max_open=300)
    assert len(sent) == 301 and len(records) == len(trace)  # one past the cap is the one that tripped it
    skipped = [r for r in records if r["skipped"]]
    assert len(skipped) == len(trace) - 301 and all(r["completed"] is None and r["dispatched"] == r["scheduled"] for r in skipped)
    stats = replay.window_stats(records, "text", BUCKETS)
    assert stats["verdict"] == "miss" and stats["skipped"] == len(skipped) and stats["lag_p99_ms"] == 0.0


def test_a_window_that_keeps_up_never_skips_anything():
    trace = replay.build_trace(100.0, 5.0, "s", BUCKETS)
    fake = FakeClock()

    def submit(payload, on_done):
        fake.reply_in(0.01, on_done, None)

    records = replay.run_window(trace, submit, fake.clock, fake.sleep, drain_timeout_s=2.0, max_open=30)
    assert not any(r["skipped"] for r in records) and all(r["completed"] is not None for r in records)


def test_the_backlog_cap_is_three_seconds_of_arrivals_with_a_floor(monkeypatch):
    import sys
    import types

    caps = []
    monkeypatch.setitem(sys.modules, "triton_io", types.SimpleNamespace(infer_async=None))
    monkeypatch.setattr(replay, "run_window", lambda *a, **k: caps.append(k["max_open"]) or [])
    for rate in (160.0, 3.75):
        bench_triton.run_window([None], "e", "n", [None], replay.build_trace(rate, 60.0, "s", BUCKETS))
    assert 470 <= caps[0] <= 490 and caps[1] == 30


def test_replay_rates_option_runs_exactly_the_listed_rates_and_nothing_planned(tmp_path, monkeypatch):
    import sys
    import types

    ran = []
    monkeypatch.setitem(sys.modules, "triton_io", types.SimpleNamespace(connect=lambda: object()))
    monkeypatch.setattr(bench_triton, "require_cuda", lambda: None)
    monkeypatch.setattr(bench_triton, "load_payloads", lambda kind: (["a"], [16]))
    monkeypatch.setattr(bench_triton, "run_rate", lambda clients, arm, kind, rate, *a: ran.append((arm, kind, rate)))
    assert bench_triton.replay_main(["--pair", "1", "--arm", "ort", "--kind", "text", "--root", str(tmp_path),
                                     "--rates", "60,120"]) == 0
    assert ran == [("ort", "text", 60.0), ("ort", "text", 120.0)]
