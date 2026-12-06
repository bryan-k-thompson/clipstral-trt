"""Collect GPU fit, gRPC parity and serving-session logs for the ORT CUDA feasibility check."""

import os
import subprocess
import sys
import tempfile
from pathlib import Path

from common import RESULTS, ROOT, VramSampler, write_json


def run_spike(out: Path) -> bool:
    evidence = {"gpu_fit": "unverified", "parity": "unverified", "placement": "unverified"}
    name = f"clipstral-ort-{out.name}"
    env = dict(os.environ, TRITON_NAME=name, TRITON_IMAGE="clipstral-ort-spike:26.07",
               TRITON_LOG_VERBOSE="1")  # the placement check reads ORT's verbose node assignments
    env.pop("TRITON_GRPC_URL", None)  # connect only to the locally started serving session
    parity = [sys.executable, ROOT / "scripts/parity.py"]

    try:
        gpu = subprocess.check_output([
            "nvidia-smi", "-i", "0", "--query-gpu=name,driver_version,memory.total",
            "--format=csv,noheader,nounits",
        ], text=True, stderr=subprocess.STDOUT).strip()
        gpu_name, driver, total = (part.strip() for part in gpu.split(","))
        evidence.update(gpu=gpu_name, driver=driver, device_total_mib=int(total))
        names = subprocess.check_output(["docker", "ps", "--format", "{{.Names}}"],
                                        text=True, stderr=subprocess.STDOUT).splitlines()
        reserved = {"clipstral-triton", "clipstral-triton-ort", os.environ.get("TRITON_NAME")}
        if any(container in reserved or container.startswith("clipstral-ort-") for container in names):
            raise RuntimeError("A Clipstral server is already running. Stop it before generating FP32 references.")

        with tempfile.TemporaryDirectory(prefix="clipstral-ort-repo-") as stage:
            stage = Path(stage)
            reference = stage / "reference.json"
            repo = stage / "repo"
            repo.mkdir()
            subprocess.run([*parity, "--write-reference", reference], check=True, env=env)
            sampler = VramSampler()
            evidence["idle_mib"] = sampler.idle
            try:
                with sampler:
                    subprocess.run([ROOT / "scripts/serve.sh", "--ort", repo], check=True, env=env)
                    parity_result = subprocess.run([
                        *parity, "--check-reference", reference, "--output", out / "parity.json",
                    ], check=False, env=env)
                    evidence["parity_exit_code"] = parity_result.returncode
                    if (out / "parity.json").is_file():
                        evidence["parity"] = "passed" if parity_result.returncode == 0 else "failed"
            finally:
                try:
                    with (out / "triton.log").open("w") as logs:
                        result = subprocess.run(["docker", "logs", name], stdout=logs,
                                                stderr=subprocess.STDOUT, check=False)
                        evidence["logs_exit_code"] = result.returncode
                finally:
                    result = subprocess.run(["docker", "rm", "-f", name], capture_output=True,
                                            text=True, check=False)
                    if result.returncode and "No such container" not in result.stderr:
                        raise RuntimeError(f"Could not remove spike container {name}: {result.stderr.strip()}")
                    evidence["peak_mib"] = sampler.peak

            if evidence["parity"] != "unverified":
                evidence["gpu_fit"] = "passed" if evidence["peak_mib"] <= evidence["device_total_mib"] else "failed"
    except (OSError, ValueError, RuntimeError, subprocess.CalledProcessError) as exc:
        error = str(exc)
        if isinstance(exc, subprocess.CalledProcessError) and exc.output:
            error += f"\n{exc.output.strip()}"
        evidence["error"] = error
        print(f"ERROR: {error}", file=sys.stderr)
    finally:
        write_json(out / "evidence.json", evidence)

    print(f"Spike evidence: {out}")
    if evidence["gpu_fit"] == evidence["parity"] == "passed" and evidence.get("logs_exit_code") == 0:
        print("Review both sessions' node placements in triton.log before proceeding to the sweeps.")
        return True
    return False


def main() -> int:
    base = RESULTS / "cycle2/spike"
    base.mkdir(parents=True, exist_ok=True)
    out = Path(tempfile.mkdtemp(prefix="run-", dir=base))
    return 0 if run_spike(out) else 1


if __name__ == "__main__":
    sys.exit(main())
