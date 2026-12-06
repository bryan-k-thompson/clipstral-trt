"""CPU-only checks for the sweep orchestration: pair order, resumable planning, contamination, teardown."""

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import cycle2_bench  # noqa: E402
import replay  # noqa: E402

DEMO = Path(__file__).resolve().parents[1]
CLEAN = {"used_mib": 3500, "util_pct": 2, "compute_apps": [], "other_containers": ["db", "ollama"]}


def test_pairs_alternate_backend_order_ab_ba_ab():
    assert cycle2_bench.ORDERS == (("native", "ort"), ("ort", "native"), ("native", "ort"))


def test_clean_session_has_no_contamination_reasons():
    assert cycle2_bench.contamination(CLEAN, dict(CLEAN, used_mib=3600)) == []


def test_each_sign_of_another_gpu_user_marks_the_session_contaminated():
    assert cycle2_bench.contamination(CLEAN, dict(CLEAN, used_mib=11000))
    assert cycle2_bench.contamination(dict(CLEAN, util_pct=60), CLEAN)
    assert cycle2_bench.contamination(CLEAN, dict(CLEAN, util_pct=60))
    assert cycle2_bench.contamination(CLEAN, dict(CLEAN, compute_apps=["123, python, 900 MiB"]))
    assert cycle2_bench.contamination(CLEAN, dict(CLEAN, other_containers=["db"]))


def test_pending_is_empty_once_an_arm_has_nothing_left_so_a_rerun_resumes(tmp_path):
    kind_dir = tmp_path / "pair1" / "text"
    for arm in ("native", "ort"):
        for rate, verdict in {30.0: "pass", 60.0: "miss"}.items():
            path = kind_dir / arm / f"rate_{replay.rate_name(rate)}.json"
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps({"rate": rate, "stats": {"verdict": verdict}}))
    # the 30-60 bracket still needs 45 on both arms; image has nothing run yet
    assert cycle2_bench.pending(tmp_path, 1, "native") == {"text": [45.0], "image": [10.0]}
    for arm in ("native", "ort"):
        (kind_dir / arm / "rate_45.json").write_text(json.dumps({"rate": 45.0, "stats": {"verdict": "pass"}}))
    assert cycle2_bench.pending(tmp_path, 1, "ort")["text"] == [52.5]


def test_make_targets_exist_and_the_bench_recipe_tears_down_itself():
    makefile = (DEMO / "Makefile").read_text()
    assert "cycle2-bench cycle2-report" in makefile.split(".PHONY:")[1].splitlines()[0]
    recipe = makefile.split("cycle2-bench:")[1].split("\n\n")[0]
    assert "trap '$(STOP)' EXIT" in recipe and "scripts/cycle2_bench.py" in recipe
    assert "scripts/report_cycle2.py" in makefile.split("cycle2-report:")[1].split("\n\n")[0]
    assert "stop_servers()" in (DEMO / "scripts/cycle2_bench.py").read_text().split("finally:")[-1]


class FakeGpu:
    """Stands in for the GPU, docker and the child scripts so a whole session runs on the CPU."""

    def __init__(self, monkeypatch, snapshots, written):
        self.snapshots, self.written, self.calls = list(snapshots), written, []
        monkeypatch.setattr(cycle2_bench, "stop_servers", lambda: self.calls.append("stop"))
        monkeypatch.setattr(cycle2_bench.time, "sleep", lambda s: None)
        monkeypatch.setattr(cycle2_bench, "gpu_snapshot", lambda: self.snapshots.pop(0))
        monkeypatch.setattr(cycle2_bench.provenance, "check_native", lambda: {"onnx": {}, "plans": {}})
        monkeypatch.setattr(cycle2_bench, "run", self.run)
        monkeypatch.setattr(cycle2_bench.subprocess, "run", self.child)
        monkeypatch.setattr(cycle2_bench, "VramSampler", FakeSampler)

    def run(self, cmd, **kwargs):
        self.calls.append([str(c) for c in cmd])
        if "bench_triton.py" in " ".join(str(c) for c in cmd):  # the replay writes a rate file under the pair's kind directory
            kind = str(cmd[cmd.index("--kind") + 1])
            path = self.written / f"pair1" / kind / "native" / "rate_30.json"
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps({"rate": 30, "stats": {"verdict": "pass"}}))

    def child(self, cmd, **kwargs):  # parity.py
        out = Path(cmd[cmd.index("--output") + 1])
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps({"passed": True}))
        return type("Done", (), {"returncode": 0})()


class FakeSampler:
    idle, peak = 3300, 7000

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


IDLE = {"used_mib": 3300, "util_pct": 1, "compute_apps": [], "other_containers": []}


def test_a_clean_session_writes_its_record_and_keeps_its_rate_files(tmp_path, monkeypatch):
    FakeGpu(monkeypatch, [IDLE, IDLE], tmp_path)
    assert cycle2_bench.session(tmp_path, 1, "native", 1, {}) is True
    record = json.loads((tmp_path / "pair1" / "native_round1_session.json").read_text())
    assert record["contamination"] == [] and record["gpu_start"] == cycle2_bench.redact(IDLE) and record["gpu_end"] == cycle2_bench.redact(IDLE)
    assert record["device_peak_mib"] == 7000 and record["parity_exit_code"] == 0
    assert (tmp_path / "pair1" / "text" / "native" / "rate_30.json").exists()


def test_a_contaminated_session_is_quarantined_and_leaves_no_rate_files_behind(tmp_path, monkeypatch):
    busy = dict(IDLE, used_mib=11000, compute_apps=["123, ollama, 7900 MiB"])
    FakeGpu(monkeypatch, [IDLE, busy], tmp_path)
    assert cycle2_bench.session(tmp_path, 1, "native", 1, {}) is False
    assert not (tmp_path / "pair1" / "text" / "native" / "rate_30.json").exists()
    moved = tmp_path / "pair1" / "contaminated" / "native_round1_attempt1"
    assert (moved / "text" / "native" / "rate_30.json").exists() and (moved / "session.json").exists()
    assert json.loads((moved / "session.json").read_text())["contamination"]


def test_a_second_session_for_the_same_arm_never_overwrites_the_first_record(tmp_path, monkeypatch):
    FakeGpu(monkeypatch, [IDLE, IDLE, IDLE, IDLE], tmp_path)
    assert cycle2_bench.session(tmp_path, 1, "native", 1, {}) is True
    first = (tmp_path / "pair1" / "native_round1_session.json").read_text()
    assert cycle2_bench.session(tmp_path, 1, "native", 1, {}) is True
    assert (tmp_path / "pair1" / "native_round1_session.json").read_text() == first
    assert json.loads((tmp_path / "pair1" / "native_round2_session.json").read_text())["round"] == 2
    assert (tmp_path / "pair1" / "native_round2_parity.json").exists()


def test_an_unmeasured_session_peak_does_not_stop_the_record_being_written(tmp_path, monkeypatch):
    class BrokenPeak(FakeSampler):
        @property
        def peak(self):
            raise RuntimeError("VRAM sampling failed, peak not measured")

    FakeGpu(monkeypatch, [IDLE, IDLE], tmp_path)
    monkeypatch.setattr(cycle2_bench, "VramSampler", BrokenPeak)
    assert cycle2_bench.session(tmp_path, 1, "native", 1, {}) is True
    record = json.loads((tmp_path / "pair1" / "native_round1_session.json").read_text())
    assert record["device_peak_mib"] is None and "not measured" in record["vram_error"]
    assert record["contamination"] == []


def test_a_failing_session_saves_the_server_log_before_the_container_is_removed(tmp_path, monkeypatch):
    gpu = FakeGpu(monkeypatch, [IDLE, IDLE], tmp_path)
    monkeypatch.setattr(cycle2_bench, "save_server_logs", lambda path: gpu.calls.append(("logs", path.name)))

    def broken(cmd, **kwargs):
        if "bench_triton.py" in " ".join(str(c) for c in cmd):
            raise RuntimeError("replay died")

    monkeypatch.setattr(cycle2_bench, "run", lambda cmd, **kw: gpu.run(cmd, **kw) or broken(cmd, **kw))
    with pytest.raises(RuntimeError):
        cycle2_bench.session(tmp_path, 1, "native", 1, {})
    assert ("logs", "native_round1_server_failure.log") in gpu.calls
    assert gpu.calls.index(("logs", "native_round1_server_failure.log")) < len(gpu.calls) - 1 - gpu.calls[::-1].index("stop")
    assert (tmp_path / "pair1" / "native_round1_session.json").exists()


def test_a_clean_session_saves_no_server_log(tmp_path, monkeypatch):
    gpu = FakeGpu(monkeypatch, [IDLE, IDLE], tmp_path)
    monkeypatch.setattr(cycle2_bench, "save_server_logs", lambda path: gpu.calls.append(("logs", path.name)))
    assert cycle2_bench.session(tmp_path, 1, "native", 1, {}) is True
    assert not [c for c in gpu.calls if isinstance(c, tuple)]


def test_saved_session_records_never_name_other_containers(tmp_path, monkeypatch):
    others = dict(IDLE, other_containers=["private-project-db", "family-media-sync"])
    FakeGpu(monkeypatch, [others, others], tmp_path)
    assert cycle2_bench.session(tmp_path, 1, "native", 1, {}) is True
    text = (tmp_path / "pair1" / "native_round1_session.json").read_text()
    assert "private-project" not in text and "family-media" not in text
    saved = json.loads(text)["gpu_start"]["other_containers"]
    assert saved["count"] == 2 and saved["digest"] == cycle2_bench.redact(others)["other_containers"]["digest"]


def test_the_digest_shows_that_the_set_of_other_containers_changed():
    a, b = dict(IDLE, other_containers=["x", "z"]), dict(IDLE, other_containers=["x", "y"])  # same count, other names
    assert cycle2_bench.redact(a)["other_containers"] != cycle2_bench.redact(b)["other_containers"]
    assert cycle2_bench.redact(a)["other_containers"] == cycle2_bench.redact(dict(a))["other_containers"]


def test_a_diagnostic_session_runs_exactly_the_listed_rates_under_its_own_root(tmp_path, monkeypatch):
    gpu = FakeGpu(monkeypatch, [IDLE, IDLE], tmp_path)
    assert cycle2_bench.session(tmp_path, 1, "native", 1, {}, fixed={"text": [60.0, 120.0]}) is True
    replays = [c for c in gpu.calls if isinstance(c, list) and "bench_triton.py" in " ".join(c)]
    assert len(replays) == 1  # text only: no image replay and nothing the sweep planner would add
    cmd = replays[0]
    assert cmd[cmd.index("--rates") + 1] == "60.0,120.0" and cmd[cmd.index("--root") + 1] == str(tmp_path)


def test_the_diagnostic_never_writes_into_the_sweeps_and_stays_text_only():
    assert cycle2_bench.DIAGNOSTICS != cycle2_bench.SWEEPS and cycle2_bench.SWEEPS not in cycle2_bench.DIAGNOSTICS.parents
    assert set(cycle2_bench.DIAGNOSTIC_RATES) == {"ort", "native"}
    assert all(set(jobs) == {"text"} for jobs in cycle2_bench.DIAGNOSTIC_RATES.values())
    assert min(cycle2_bench.DIAGNOSTIC_RATES["native"]["text"]) > 240  # the ranges the sweeps already cover are not rerun


GOOD = {"rate": 45, "stats": {"verdict": "pass", "completed": 10, "scheduled": 10, "p95_ms": 5.0, "embeddings_per_s": 9.0}}


def diagnostic_dir(tmp_path, monkeypatch, arm="ort", rates=("45", "60")):
    """A diagnostics root with complete rate files and a clean session record that vouches for them."""
    monkeypatch.setattr(cycle2_bench, "DIAGNOSTICS", tmp_path)
    out = tmp_path / "pair1"
    (out / "text" / arm).mkdir(parents=True)
    for rate in rates:
        (out / "text" / arm / f"rate_{rate}.json").write_text(json.dumps(dict(GOOD, rate=float(rate))))
    files = {f"text/{arm}/rate_{r}.json": cycle2_bench._sha256(out / "text" / arm / f"rate_{r}.json") for r in rates}
    (out / f"{arm}_round1_session.json").write_text(json.dumps({"contamination": [], "files": files}))
    return out


def test_a_clean_diagnostic_session_with_a_missing_rate_result_is_not_skipped(tmp_path, monkeypatch):
    out = diagnostic_dir(tmp_path, monkeypatch)
    jobs = {"text": [45.0, 60.0]}
    assert cycle2_bench.diagnostic_done("ort", jobs)
    assert not cycle2_bench.diagnostic_done("ort", {"text": [45.0, 60.0, 90.0]})
    (out / "text" / "ort" / "rate_60.json").unlink()
    assert not cycle2_bench.diagnostic_done("ort", jobs)


def test_an_empty_or_truncated_rate_file_is_not_a_finished_diagnostic(tmp_path, monkeypatch):
    out = diagnostic_dir(tmp_path, monkeypatch)
    jobs = {"text": [45.0, 60.0]}
    for text in ("{}", '{"rate": 60, "stats": {"verdict": "pass"}}', '{"rate": 60, "sta'):
        (out / "text" / "ort" / "rate_60.json").write_text(text)
        record = json.loads((out / "ort_round1_session.json").read_text())
        record["files"]["text/ort/rate_60.json"] = cycle2_bench._sha256(out / "text" / "ort" / "rate_60.json")
        (out / "ort_round1_session.json").write_text(json.dumps(record))  # even a record that vouches for it
        assert not cycle2_bench.diagnostic_done("ort", jobs), text


def test_a_rate_file_rewritten_after_the_clean_record_is_not_a_finished_diagnostic(tmp_path, monkeypatch):
    out = diagnostic_dir(tmp_path, monkeypatch)
    jobs = {"text": [45.0, 60.0]}
    assert cycle2_bench.diagnostic_done("ort", jobs)
    # an interrupted rerun replaced a file but never wrote its own record: the old record no longer covers it
    (out / "text" / "ort" / "rate_60.json").write_text(json.dumps(dict(GOOD, rate=60.0, note="rerun")))
    assert not cycle2_bench.diagnostic_done("ort", jobs)
    cycle2_bench._stage_out_unrecorded("ort", jobs)
    assert not (out / "text" / "ort" / "rate_60.json").exists()
    assert (out / "text" / "ort" / "rate_45.json").exists()  # the file the record still vouches for stays
    assert (out / "contaminated" / "unrecorded_ort_1" / "text" / "ort" / "rate_60.json").exists()


def test_a_clean_record_without_a_file_list_or_with_a_contamination_does_not_finish_a_diagnostic(tmp_path, monkeypatch):
    out = diagnostic_dir(tmp_path, monkeypatch)
    jobs = {"text": [45.0, 60.0]}
    record = json.loads((out / "ort_round1_session.json").read_text())
    (out / "ort_round1_session.json").write_text(json.dumps({"contamination": []}))  # no list of the files it covers
    assert not cycle2_bench.diagnostic_done("ort", jobs)
    (out / "ort_round1_session.json").write_text(json.dumps(dict(record, contamination=["shared"])))
    assert not cycle2_bench.diagnostic_done("ort", jobs)
    (out / "ort_round2_session.json").write_text(json.dumps(record))  # a later clean retry does count
    assert cycle2_bench.diagnostic_done("ort", jobs)


def test_a_replay_that_raises_after_writing_a_rate_still_quarantines_a_contaminated_session(tmp_path, monkeypatch):
    class Dies(FakeGpu):
        def run(self, cmd, **kwargs):
            super().run(cmd, **kwargs)
            if "bench_triton.py" in " ".join(str(c) for c in cmd):
                raise KeyboardInterrupt("interrupted after the replay wrote a rate")

    busy = dict(IDLE, used_mib=11000, compute_apps=["123, other, 7900 MiB"])
    Dies(monkeypatch, [IDLE, busy], tmp_path)
    monkeypatch.setattr(cycle2_bench, "save_server_logs", lambda path: None)
    with pytest.raises(KeyboardInterrupt):
        cycle2_bench.session(tmp_path, 1, "native", 1, {})
    assert not (tmp_path / "pair1" / "text" / "native" / "rate_30.json").exists()
    moved = tmp_path / "pair1" / "contaminated" / "native_round1_attempt1"
    assert (moved / "text" / "native" / "rate_30.json").exists() and (moved / "session.json").exists()
    assert json.loads((tmp_path / "pair1" / "native_round1_session.json").read_text())["contamination"]


def test_a_session_whose_end_snapshot_fails_counts_as_contaminated_and_keeps_the_error(tmp_path, monkeypatch):
    gpu = FakeGpu(monkeypatch, [IDLE], tmp_path)  # the second snapshot raises IndexError
    assert cycle2_bench.session(tmp_path, 1, "native", 1, {}) is False
    record = json.loads((tmp_path / "pair1" / "native_round1_session.json").read_text())
    assert "end snapshot failed" in record["contamination"][0]
    assert not (tmp_path / "pair1" / "text" / "native" / "rate_30.json").exists()


def test_a_clean_session_record_lists_the_rate_files_it_wrote_with_their_hashes(tmp_path, monkeypatch):
    FakeGpu(monkeypatch, [IDLE, IDLE], tmp_path)
    assert cycle2_bench.session(tmp_path, 1, "native", 1, {}) is True
    record = json.loads((tmp_path / "pair1" / "native_round1_session.json").read_text())
    path = tmp_path / "pair1" / "text" / "native" / "rate_30.json"
    assert record["files"]["text/native/rate_30.json"] == cycle2_bench._sha256(path)
    assert not any("parity" in name or "session" in name for name in record["files"])


def test_a_rate_file_whose_stats_is_a_list_of_field_names_is_not_valid(tmp_path):
    path = tmp_path / "rate_30.json"
    path.write_text(json.dumps({"rate": 30, "stats": list(cycle2_bench.RATE_STATS)}))
    assert not cycle2_bench.valid_rate_file(path)


@pytest.mark.parametrize("failure", ["hash", "list"])
def test_a_hash_or_listing_failure_does_not_skip_the_quarantine_and_is_recorded(tmp_path, monkeypatch, failure):
    busy = dict(IDLE, used_mib=11000, compute_apps=["123, other, 7900 MiB"])
    FakeGpu(monkeypatch, [IDLE, busy if failure == "hash" else IDLE], tmp_path)
    if failure == "hash":
        def unreadable(path):
            raise OSError(f"{path.name} vanished")
        monkeypatch.setattr(cycle2_bench, "_sha256", unreadable)
    else:
        def unlistable(directory, before):
            raise OSError("cannot list")
        monkeypatch.setattr(cycle2_bench, "_written_since", unlistable)
    assert cycle2_bench.session(tmp_path, 1, "native", 1, {}) is False  # raised before the fix
    record = json.loads((tmp_path / "pair1" / "native_round1_session.json").read_text())
    assert record["files_error"] in record["contamination"]
    assert ("vanished" if failure == "hash" else "cannot list") in record["files_error"]
    if failure == "hash":  # the contamination quarantine still ran for the files that exist
        assert not (tmp_path / "pair1" / "text" / "native" / "rate_30.json").exists()
        moved = tmp_path / "pair1" / "contaminated" / "native_round1_attempt1"
        assert (moved / "text" / "native" / "rate_30.json").exists() and (moved / "session.json").exists()


@pytest.mark.parametrize("data", [
    {"rate": None, "stats": dict(GOOD["stats"])},
    {"rate": True, "stats": dict(GOOD["stats"])},
    {"rate": "60", "stats": dict(GOOD["stats"])},
    {"rate": float("nan"), "stats": dict(GOOD["stats"])},
    *({"rate": 60.0, "stats": dict(GOOD["stats"], **{key: None})} for key in cycle2_bench.RATE_STATS),
])
def test_a_rate_file_with_a_null_or_non_numeric_rate_or_a_null_stat_is_not_valid(tmp_path, data):
    path = tmp_path / "rate_60.json"
    path.write_text(json.dumps(data))
    assert not cycle2_bench.valid_rate_file(path)
    path.write_text(json.dumps(GOOD))
    assert cycle2_bench.valid_rate_file(path)
