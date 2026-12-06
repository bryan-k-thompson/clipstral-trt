"""Timing summary, trtexec parsing and the parity gate that the benchmark and report depend on."""

import json
import subprocess
import sys
import types

import pytest

import bench_triton
import common
import report

TRTEXEC_OK = """&&&& RUNNING TensorRT.trtexec [TensorRT v110100] # trtexec --shapes=input_ids:32x32,attention_mask:32x32
[I] Throughput: 136.88 qps
[12/04/2026-03:32:51] [I] Latency: min = 7.05 ms, max = 8.09 ms, mean = 7.30 ms, median = 7.31 ms, percentile(50%) = 7.31696 ms, percentile(95%) = 7.81494 ms
[12/04/2026-03:32:51] [I] H2D Latency: min = 0 ms, max = 0 ms, mean = 0 ms
[12/04/2026-03:32:51] [I] D2H Latency: min = 0 ms, max = 0 ms, mean = 0 ms
[12/04/2026-03:32:51] [I] GPU Compute Time: min = 1 ms, percentile(50%) = 1.5 ms, percentile(95%) = 1.9 ms
&&&& PASSED TensorRT.trtexec [TensorRT v110100] # trtexec --loadEngine=engines/image.plan
"""


def test_summarize_percentiles_and_throughput():
    row = common.summarize([float(i) for i in range(1, 101)], batch=8)
    assert row["p50_ms"] == 50.5
    assert row["p95_ms"] == pytest.approx(95.05)
    assert row["items_per_s"] == round(8 * 1000 / 50.5, 1)
    assert row["n"] == 100


def test_parse_trtexec_reads_latency_line_not_gpu_compute():
    row = report.parse_trtexec(TRTEXEC_OK, batch=32)
    assert (row["p50_ms"], row["p95_ms"]) == (7.31696, 7.81494)
    assert row["items_per_s"] == round(136.88 * 32, 1)
    assert row["seq_len"] == 32


@pytest.mark.parametrize("log", [TRTEXEC_OK.replace("PASSED", "FAILED"),
                                 TRTEXEC_OK.replace("percentile(95%) = 7.81494 ms", ""),
                                 TRTEXEC_OK.replace("H2D Latency: min = 0 ms, max = 0 ms", "H2D Latency: min = 0 ms, max = 0.4 ms")])
def test_parse_trtexec_rejects_failed_or_incomplete_logs(log):
    with pytest.raises(ValueError):
        report.parse_trtexec(log, batch=1)


@pytest.mark.parametrize("content,expected", [
    (None, False), ("not json", False), ({"passed": False}, False), ({"passed": "true"}, False), ({}, False),
    ({"passed": True}, True),
])
def test_parity_passed_only_on_explicit_true(tmp_path, content, expected):
    path = tmp_path / "parity.json"
    if content is not None:
        path.write_text(content if isinstance(content, str) else json.dumps(content))
    assert common.parity_passed(path) is expected


GOOD = {"triton_text": {"min": 0.9999, "mean": 0.9999}, "triton_image": {"min": 0.9995, "mean": 0.9998}}


def test_parity_gate_passes_good_rows():
    assert common.parity_failures(GOOD, True) == []


@pytest.mark.parametrize("rows,matches", [
    ({**GOOD, "triton_image": {"min": 0.98, "mean": 0.999}}, True),   # one bad embedding
    ({**GOOD, "triton_text": {"min": 0.995, "mean": 0.994}}, True),   # mean too low
    ({"triton_text": GOOD["triton_text"]}, True),                     # modality missing
    (GOOD, False),                                                    # retrieval changed
    ({**GOOD, "triton_text": {"min": float("nan"), "mean": 0.9999}}, True),  # NaN compares False
    ({**GOOD, "triton_image": {"min": 0.9995, "mean": float("inf")}}, True),
])
def test_parity_gate_fails_bad_rows(rows, matches):
    assert common.parity_failures(rows, matches)


def test_parse_trtexec_reads_the_committed_logs():
    for path in sorted((common.RESULTS / "raw").glob("trtexec_*_b*.txt")):
        batch = int(path.stem.rsplit("_b", 1)[1])
        row = report.parse_trtexec(path.read_text(), batch)
        assert 0 < row["p50_ms"] <= row["p95_ms"], path.name


@pytest.mark.parametrize("module", [bench_triton, report])
def test_benchmark_and_report_refuse_without_parity(monkeypatch, tmp_path, module):
    monkeypatch.setattr(module, "parity_passed", lambda *a, **k: False)
    monkeypatch.setattr(module, "RESULTS", tmp_path)
    if module is report:
        monkeypatch.setattr(report, "RAW", tmp_path)
    else:
        monkeypatch.setattr(bench_triton, "require_cuda", lambda: pytest.fail("ran past the parity guard"))
    try:
        module.main()
    except SystemExit as exc:
        assert exc.code not in (0, None) and "parity" in str(exc.code)
    except Exception as exc:  # noqa: BLE001 - anything else means the guard did not stop it
        pytest.fail(f"ran past the parity guard: {exc!r}")
    else:
        pytest.fail("ran past the parity guard")
    assert list(tmp_path.iterdir()) == []


def _encoder_raw(torch_seq, trt_seq):
    row = {"batch": 1, "p50_ms": 1.0, "p95_ms": 2.0, "items_per_s": 1.0}
    torch_raw = {m: {"encoder": [{**row, "seq_len": torch_seq if m == "text" else None}], "e2e": [row]}
                 for m in ("text", "image")}
    triton_raw = {m: {"e2e": [row]} for m in ("text", "image")}
    trt = {"text": [{**row, "seq_len": trt_seq}], "image": [{**row, "seq_len": None}]}
    return torch_raw, triton_raw, trt


def test_report_refuses_text_encoder_timings_at_different_shapes():
    assert report.build_rows(*_encoder_raw(32, 32))
    with pytest.raises(ValueError, match="seq_len"):
        report.build_rows(*_encoder_raw(13, 32))


@pytest.mark.parametrize("torch_seq,trt_seq,side", [(None, 32, "PyTorch"), (32, None, "TensorRT")])
def test_report_names_the_side_missing_a_text_seq_len(torch_seq, trt_seq, side):
    with pytest.raises(ValueError, match=f"seq_len missing for {side}"):
        report.build_rows(*_encoder_raw(torch_seq, trt_seq))


@pytest.mark.parametrize("raw", ["0", "1", "129", "abc", "-5", "3.5"])
def test_encoder_text_len_rejects_values_outside_the_engine_range(raw):
    with pytest.raises(SystemExit, match="TEXT_LEN"):
        common.encoder_text_len({"TEXT_LEN": raw})
    assert common.encoder_text_len({}) == 32 and common.encoder_text_len({"TEXT_LEN": "128"}) == 128


def test_committed_text_encoder_timings_use_the_same_shape():
    torch_rows = json.loads((common.RESULTS / "raw" / "torch.json").read_text())["text"]["encoder"]
    for r in torch_rows:
        log = (common.RESULTS / "raw" / f"trtexec_text_b{r['batch']}.txt").read_text()
        assert r.get("seq_len") == report.parse_trtexec(log, r["batch"])["seq_len"] == common.encoder_text_len({})


def test_concurrent_benchmark_fails_when_any_worker_fails():
    calls = iter([lambda: None, lambda: None, lambda: 1 / 0, lambda: None])  # one of four workers fails
    with pytest.raises(RuntimeError, match="workers failed"):
        bench_triton.concurrent(lambda: next(calls), workers=4, per_worker=3)


def test_vram_sampler_never_reports_an_unmeasured_peak(monkeypatch):
    calls = iter([1000])
    monkeypatch.setattr(common, "gpu_used_mib", lambda: next(calls))  # second call raises StopIteration
    with common.VramSampler(interval_s=0.01) as vram:
        vram._thread.join(timeout=2)
    with pytest.raises(RuntimeError, match="VRAM sampling failed"):
        vram.delta_mib


def test_triton_client_honours_the_grpc_port_serve_uses(monkeypatch):
    import importlib.util
    class Stub(types.ModuleType):  # numpy and tritonclient are only needed for annotations at import
        def __getattr__(self, name):
            return object

    for name in ("numpy", "tritonclient", "tritonclient.grpc"):
        monkeypatch.setitem(sys.modules, name, Stub(name))
    sys.modules["tritonclient"].grpc = sys.modules["tritonclient.grpc"]
    monkeypatch.delenv("TRITON_GRPC_URL", raising=False)
    monkeypatch.setenv("TRITON_GRPC_PORT", "19001")
    spec = importlib.util.spec_from_file_location("triton_io_port", common.ROOT / "scripts" / "triton_io.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    assert module.URL == "localhost:19001"


def test_make_all_stops_triton_when_a_triton_step_fails():
    import subprocess
    out = subprocess.run(["make", "-n", "all"], cwd=common.ROOT, check=True, capture_output=True, text=True).stdout
    line = next(ln for ln in out.splitlines() if "scripts/serve.sh" in ln)
    assert line.startswith("trap 'docker rm -f") and "EXIT" in line.split("scripts/serve.sh")[0]
    assert "scripts/report.py" in line  # every step that needs Triton runs under the trap


def test_vram_sampler_skips_one_failed_poll_but_not_a_run_of_them(monkeypatch):
    seq = iter([1000, None, 1500, None, None, None, None, None])  # a single failure, then five in a row

    def poll():
        value = next(seq)
        if value is None:
            raise subprocess.CalledProcessError(255, "nvidia-smi")
        return value

    monkeypatch.setattr(common, "gpu_used_mib", poll)
    with common.VramSampler(interval_s=0.001) as vram:
        vram._thread.join(timeout=2)
    assert vram._peak == 1500  # the poll after the single failure was still taken
    with pytest.raises(RuntimeError, match="VRAM sampling failed"):
        vram.peak
