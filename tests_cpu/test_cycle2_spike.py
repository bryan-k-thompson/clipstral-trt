import json
import subprocess
from pathlib import Path

import pytest

import spike_cycle2


@pytest.mark.parametrize("fail_startup", [False, True])
def test_spike_orders_reference_sampling_and_teardown(monkeypatch, tmp_path, fail_startup):
    events = []
    staged_repo = None

    class Sampler:
        idle = 4096
        peak = 9000

        def __enter__(self):
            events.append("sampling started")

        def __exit__(self, *exc):
            events.append("sampling stopped")

    def check_output(command, **kwargs):
        return "NVIDIA GeForce RTX 5080, 610.88, 16303\n" if command[0] == "nvidia-smi" else ""

    def run(command, **kwargs):
        nonlocal staged_repo
        if "--write-reference" in command:
            events.append("reference")
        elif "--ort" in command:
            events.append("serve")
            staged_repo = Path(command[-1])
            assert staged_repo.is_dir()
            assert "TRITON_GRPC_URL" not in kwargs["env"]
            assert kwargs["env"]["TRITON_LOG_VERBOSE"] == "1"
            if fail_startup:
                raise subprocess.CalledProcessError(1, command)
        elif "--check-reference" in command:
            events.append("parity")
            Path(command[-1]).write_text('{}')
        else:
            events.append(command[1])
            assert staged_repo.is_dir()
        return subprocess.CompletedProcess(command, 0)

    monkeypatch.setenv("TRITON_GRPC_URL", "some-other-serving-session:8001")
    monkeypatch.setattr(spike_cycle2, "VramSampler", Sampler)
    monkeypatch.setattr(spike_cycle2.subprocess, "check_output", check_output)
    monkeypatch.setattr(spike_cycle2.subprocess, "run", run)

    assert spike_cycle2.run_spike(tmp_path) is (not fail_startup)
    assert events == ["reference", "sampling started", "serve", *([] if fail_startup else ["parity"]),
                      "sampling stopped", "logs", "rm"]
    assert not staged_repo.exists()
    evidence = json.loads((tmp_path / "evidence.json").read_text())
    assert evidence["idle_mib"] == 4096
    assert evidence["peak_mib"] == 9000
    assert evidence["placement"] == "unverified"
    assert evidence["gpu_fit"] == evidence["parity"] == ("unverified" if fail_startup else "passed")


def test_spike_stops_before_reference_when_cuda_preflight_fails(monkeypatch, tmp_path):
    def unavailable(command, **kwargs):
        assert command[0] == "nvidia-smi"
        raise subprocess.CalledProcessError(255, command)

    def unexpected_run(*args, **kwargs):
        pytest.fail("launched a child process after the GPU preflight failed")

    monkeypatch.setattr(spike_cycle2.subprocess, "check_output", unavailable)
    monkeypatch.setattr(spike_cycle2.subprocess, "run", unexpected_run)

    assert not spike_cycle2.run_spike(tmp_path)
    evidence = json.loads((tmp_path / "evidence.json").read_text())
    assert evidence["gpu_fit"] == evidence["parity"] == evidence["placement"] == "unverified"
    assert "255" in evidence["error"]
