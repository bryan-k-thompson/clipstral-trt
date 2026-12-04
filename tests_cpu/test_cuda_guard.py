"""The GPU-only guard must exit non-zero, never fall through to a CPU run."""

import subprocess
import sys

from conftest import SCRIPTS

PROBE = "import common; common.require_cuda(); print('FELL THROUGH TO CPU')"


def _run(tmp_path, torch_init: str) -> subprocess.CompletedProcess:
    (tmp_path / "torch").mkdir()
    (tmp_path / "torch" / "__init__.py").write_text(torch_init)
    env = {"PYTHONPATH": f"{tmp_path}:{SCRIPTS}", "PATH": "/usr/bin:/bin"}
    return subprocess.run([sys.executable, "-B", "-c", PROBE], env=env, capture_output=True, text=True, timeout=60)


def test_exits_2_when_cuda_is_unavailable(tmp_path):
    res = _run(tmp_path, "class cuda:\n    @staticmethod\n    def is_available():\n        return False\n")
    assert res.returncode == 2
    assert "FELL THROUGH" not in res.stdout
    assert "CUDA is not available" in res.stderr


def test_exits_non_zero_when_torch_is_missing(tmp_path):
    res = _run(tmp_path, "raise ImportError('no torch')\n")
    assert res.returncode != 0
    assert "FELL THROUGH" not in res.stdout
