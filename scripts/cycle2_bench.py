"""Cycle 2 capacity sweeps: native TensorRT vs ONNX Runtime CUDA EP through the same Triton server.

Runs three paired sweeps in the order native-ort, ort-native, native-ort. One backend is loaded at a time. For
each session (pair, arm) the script: stages and starts that backend's server, checks graph provenance for that
arm's own artifacts, runs a fresh parity check against the fp32 reference, runs the replay for text and image
until that arm has no rate left to run, then stops the server. Rounds repeat until both arms have run the union
of rates. Everything lands under results/cycle2/sweeps; an interrupted run resumes where it stopped.
Any failure (no CUDA, busy GPU, provenance or parity failure, server start failure) exits non-zero, and the
servers are stopped on every exit path, including SIGINT and SIGTERM.

    scripts/cycle2_bench.py [--pairs 3]
"""

import argparse
import hashlib
import json
import math
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import provenance
import replay
from common import RESULTS, ROOT, VramSampler, get_logger, gpu_used_mib, require_cuda, write_json

log = get_logger("cycle2_bench")
SWEEPS = RESULTS / "cycle2" / "sweeps"
DIAGNOSTICS = RESULTS / "cycle2" / "diagnostics"
REFERENCE = RESULTS / "cycle2" / "reference.json"
# Exploratory, run after the sweeps, one session per arm, with pair 1's text traces. Not part of any verdict.
DIAGNOSTIC_RATES = {"ort": {"text": [45.0, 60.0, 90.0, 120.0, 180.0, 240.0]}, "native": {"text": [270.0, 300.0, 360.0, 420.0]}}
ORDERS = (("native", "ort"), ("ort", "native"), ("native", "ort"))  # AB / BA / AB
KINDS = ("text", "image")
MAX_ROUNDS = 4
MAX_ATTEMPTS = 3  # reruns of a session whose GPU was shared
BUSY_MIB = 8000  # device memory in use before any Clipstral server starts; above this something else is on the GPU
CONTAINERS = ("clipstral-triton", "clipstral-triton-ort")


def pending(root: Path, pair: int, arm: str) -> dict[str, list[float]]:
    """Rates this arm still has to run in this pair, per kind (empty lists when it is done)."""
    out = {}
    for kind in KINDS:
        plan = replay.next_rates(kind, replay.load_verdicts(root / f"pair{pair}" / kind))[arm]
        if plan:
            out[kind] = plan
    return out


def stop_servers() -> None:
    for name in CONTAINERS:
        subprocess.run(["docker", "rm", "-f", name], capture_output=True, check=False)


def save_server_logs(path: Path) -> None:
    """Keep the tail of each Clipstral container's log, so a server that died mid-sweep can be diagnosed."""
    chunks = []
    for name in CONTAINERS:
        out = subprocess.run(["docker", "logs", "--tail", "400", name], capture_output=True, text=True, check=False)
        if out.returncode == 0:
            chunks.append(f"=== {name} ===\n{out.stdout}{out.stderr}")
    if chunks:
        path.write_text("\n".join(chunks))
        log.error("server log tail saved to %s", path)


def run(cmd, **kwargs):
    log.info("run: %s", " ".join(str(c) for c in cmd))
    return subprocess.run([str(c) for c in cmd], check=True, **kwargs)


def gpu_snapshot() -> dict:
    """Device memory, utilization, compute processes and the other containers running, for contamination checks."""
    query = subprocess.check_output(["nvidia-smi", "-i", "0", "--query-gpu=memory.used,utilization.gpu",
                                     "--format=csv,noheader,nounits"], text=True).strip()
    used, util = (int(x) for x in query.split(","))
    apps = subprocess.run(["nvidia-smi", "-i", "0", "--query-compute-apps=pid,process_name,used_memory",
                           "--format=csv,noheader"], capture_output=True, text=True, check=False).stdout.splitlines()
    names = subprocess.check_output(["docker", "ps", "--format", "{{.Names}}"], text=True).split()
    others = sorted(n for n in names if n not in CONTAINERS and not n.startswith("clipstral-"))
    return {"used_mib": used, "util_pct": util, "compute_apps": sorted(apps), "other_containers": others}


def redact(snapshot: dict) -> dict:
    """The snapshot as it is saved: other containers are only counted (plus a digest that shows whether the set changed).

    Names of unrelated containers on the machine are not part of the result and are not published.
    """
    names = snapshot["other_containers"]
    digest = hashlib.sha256("\n".join(names).encode()).hexdigest()[:12]
    return dict(snapshot, other_containers={"count": len(names), "digest": digest})


def contamination(start: dict, end: dict) -> list[str]:
    """Reasons another process may have used the GPU during a session (empty means clean).

    `start` is taken before the server starts and `end` after it has stopped, so with nothing else running the
    two match: same device memory (within 300 MiB), idle utilization, same compute processes and containers.
    """
    reasons = []
    if abs(end["used_mib"] - start["used_mib"]) > 300:
        reasons.append(f"device memory changed from {start['used_mib']} to {end['used_mib']} MiB across the session")
    for label, snap in (("start", start), ("end", end)):
        if snap["util_pct"] > 20:
            reasons.append(f"GPU utilization was {snap['util_pct']}% at the {label} with no Clipstral server running")
    if start["compute_apps"] != end["compute_apps"]:
        reasons.append("the GPU compute process list changed during the session")
    if start["other_containers"] != end["other_containers"]:
        reasons.append("other containers started or stopped during the session")
    return reasons


def _files(directory: Path) -> dict[Path, tuple]:
    """Every file under `directory` with a cheap change marker, so a rewritten file counts as new."""
    return {p: (p.stat().st_mtime_ns, p.stat().st_size) for p in directory.rglob("*") if p.is_file()} if directory.exists() else {}


def _written_since(directory: Path, before: dict) -> list[Path]:
    """Files that are new or rewritten since `before`, outside the quarantine."""
    return sorted(p for p, mark in _files(directory).items() if before.get(p) != mark and "contaminated" not in p.parts)


def _is_rate_summary(path: Path) -> bool:
    return path.name.startswith("rate_") and path.name.endswith(".json") and not path.name.endswith(".raw.json")


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _quarantine(pair_dir: Path, name: str, paths: list[Path]) -> Path:
    """Move `paths` under pair_dir/contaminated/`name`, keeping their layout, so they are never averaged in."""
    quarantine = pair_dir / "contaminated" / name
    quarantine.mkdir(parents=True, exist_ok=True)  # the session record is copied here even when no rate file moved
    for path in paths:
        if path.name.endswith("_session.json") or not path.exists():
            continue
        target = quarantine / path.relative_to(pair_dir)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(path), str(target))
    return quarantine


def session(root: Path, pair: int, arm: str, round_no: int, env: dict, attempt: int = 1,
            fixed: dict[str, list[float]] | None = None) -> bool:
    """One server session. Returns False (and quarantines what it wrote) if the GPU was shared during it.

    `fixed` (diagnostics) runs exactly those rates per kind instead of what the sweep planner says is pending.
    """
    pair_dir = root / f"pair{pair}"
    pair_dir.mkdir(parents=True, exist_ok=True)
    while (pair_dir / f"{arm}_round{round_no}_session.json").exists():  # a rerun or resume never overwrites a record
        round_no += 1
    prefix = pair_dir / f"{arm}_round{round_no}"
    stop_servers()
    time.sleep(5)  # let a removed container release its GPU memory
    before_files = _files(pair_dir)
    quarantine_name = f"{arm}_round{round_no}_attempt{attempt}"
    start = gpu_snapshot()
    with tempfile.TemporaryDirectory(prefix="clipstral-ort-repo-") as stage, VramSampler() as vram:
        record = {"pair": pair, "arm": arm, "round": round_no, "attempt": attempt, "device_idle_mib": vram.idle,
                  "gpu_start": redact(start)}
        try:
            if arm == "native":
                record["provenance"] = provenance.check_native()
                run([ROOT / "scripts/serve.sh"], env=env)
            else:
                run([ROOT / "scripts/serve.sh", "--ort", stage], env=env)
                record["provenance"] = provenance.check_ort(Path(stage))
            parity = subprocess.run([sys.executable, ROOT / "scripts/parity.py", "--check-reference", REFERENCE,
                                     "--output", f"{prefix}_parity.json"], check=False, env=env)
            record["parity_exit_code"] = parity.returncode
            if parity.returncode:
                raise SystemExit(f"ERROR: fresh parity failed for the {arm} backend; not benchmarking it")
            for kind, rates in (fixed if fixed is not None else pending(root, pair, arm)).items():
                log.info("pair %d %s %s: running %s", pair, arm, kind, rates)
                cmd = [sys.executable, ROOT / "scripts/bench_triton.py", "replay", "--pair", pair, "--arm", arm,
                       "--kind", kind, "--root", root]
                if fixed is not None:
                    cmd += ["--rates", ",".join(str(r) for r in rates)]
                run(cmd, env=env)
        finally:
            if sys.exc_info()[0] is not None:  # the session is failing: the container log is the evidence, keep it
                save_server_logs(Path(f"{prefix}_server_failure.log"))
            stop_servers()
            try:
                record["device_peak_mib"] = vram.peak
            except RuntimeError as exc:  # the record and the contamination check matter more than the peak
                record["device_peak_mib"], record["vram_error"] = None, str(exc)
                log.error("session peak device memory not measured: %s", exc)
            time.sleep(5)
            try:
                end = gpu_snapshot()
                record["gpu_end"] = redact(end)
                record["contamination"] = contamination(start, end)
            except Exception as exc:  # no end snapshot means the session cannot be shown clean
                record["gpu_end"], record["contamination"] = None, [f"end snapshot failed: {exc}"]
            # listing or hashing can fail (a file vanishes, an unreadable one); that must not raise past the
            # quarantine below. The error goes into the record and the session cannot count as clean.
            written, record["files"] = [], {}
            try:
                written = _written_since(pair_dir, before_files)
            except Exception as exc:
                record["files_error"] = f"could not list the files the session wrote: {exc}"
            for path in written:
                if _is_rate_summary(path):
                    try:
                        record["files"][str(path.relative_to(pair_dir))] = _sha256(path)
                    except Exception as exc:
                        record["files_error"] = f"could not hash {path.relative_to(pair_dir)}: {exc}"
            if record.get("files_error"):
                record["contamination"] = [*record["contamination"], record["files_error"]]
                log.error("session files not recorded: %s", record["files_error"])
            try:
                write_json(Path(f"{prefix}_session.json"), record)
            finally:  # a failed record write (full disk) must not leave contaminated rates where a restart counts them
                if record["contamination"]:
                    # on every exit path, a raise or an interrupt included: a restart must not count these files as done
                    quarantine = _quarantine(pair_dir, quarantine_name, written)
                    if Path(f"{prefix}_session.json").exists():
                        shutil.copy(f"{prefix}_session.json", quarantine / "session.json")
                    log.warning("pair %d %s session contaminated (%s); its rates were quarantined and will be rerun",
                                pair, arm, "; ".join(record["contamination"]))
    return not record["contamination"]


def _terminate(signum, frame):  # SIGTERM runs the same cleanup as an interrupt
    raise KeyboardInterrupt(f"signal {signum}")


RATE_STATS = ("verdict", "completed", "scheduled", "p95_ms", "embeddings_per_s")


def valid_rate_file(path: Path) -> bool:
    """True when `path` is a complete per-rate summary: a rate and the stats a verdict and the report need."""
    try:
        data = json.loads(path.read_text())
        rate, stats = data["rate"], data["stats"]
        return (isinstance(data, dict) and isinstance(rate, (int, float)) and not isinstance(rate, bool)
                and math.isfinite(rate) and isinstance(stats, dict)
                and all(stats.get(k) is not None for k in RATE_STATS) and stats["verdict"] in ("pass", "miss", "client_limit"))
    except (OSError, ValueError, KeyError, TypeError):
        return False


def _clean_records(pair_dir: Path, arm: str) -> list[dict]:
    records = []
    for path in sorted(pair_dir.glob(f"{arm}_round*_session.json")):
        try:
            record = json.loads(path.read_text())
        except ValueError:
            continue
        if record.get("contamination") == [] and isinstance(record.get("files"), dict):
            records.append(record)
    return records


def _required(pair_dir: Path, arm: str, jobs: dict[str, list[float]]) -> dict[str, Path]:
    return {f"{kind}/{arm}/rate_{rate:g}.json": pair_dir / kind / arm / f"rate_{rate:g}.json"
            for kind, rates in jobs.items() for rate in rates}


def diagnostic_done(arm: str, jobs: dict[str, list[float]]) -> bool:
    """True when one clean session record covers every listed rate and each file is still exactly what it recorded.

    Covering means the record lists the file with its hash: a file rewritten after the record (an interrupted
    rerun) or a record missing a rate does not count, and every file must hold the stats the report reads.
    """
    pair_dir = DIAGNOSTICS / "pair1"
    required = _required(pair_dir, arm, jobs)
    if not all(path.is_file() and valid_rate_file(path) for path in required.values()):
        return False
    return any(all(record["files"].get(name) == _sha256(path) for name, path in required.items())
               for record in _clean_records(pair_dir, arm))


def _stage_out_unrecorded(arm: str, jobs: dict[str, list[float]]) -> None:
    """Move this arm's rate files no clean record vouches for aside, before a rerun can mix with them."""
    pair_dir = DIAGNOSTICS / "pair1"
    vouched = {(name, digest) for record in _clean_records(pair_dir, arm) for name, digest in record["files"].items()}
    stale = [path for name, path in _required(pair_dir, arm, jobs).items()
             if path.exists() and (name, _sha256(path)) not in vouched]
    if stale:
        n = 1
        while (pair_dir / "contaminated" / f"unrecorded_{arm}_{n}").exists():
            n += 1
        _quarantine(pair_dir, f"unrecorded_{arm}_{n}", stale)
        log.warning("diagnostic %s: %d rate file(s) belong to no clean session record; moved aside", arm, len(stale))


def diagnostic(env: dict) -> None:
    """One exploratory session per arm at fixed text rates, under results/cycle2/diagnostics (never the sweeps)."""
    for arm, jobs in DIAGNOSTIC_RATES.items():
        if diagnostic_done(arm, jobs):
            log.info("diagnostic %s already ran cleanly with every listed rate; not repeating it", arm)
            continue
        _stage_out_unrecorded(arm, jobs)
        for attempt in range(1, MAX_ATTEMPTS + 1):
            if session(DIAGNOSTICS, 1, arm, 1, env, attempt, fixed=jobs):
                break
        else:
            sys.exit(f"ERROR: diagnostic {arm} was contaminated {MAX_ATTEMPTS} times; the GPU is shared")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pairs", type=int, default=3, choices=range(1, 4))
    parser.add_argument("--diagnostic", action="store_true", help="exploratory fixed-rate text run per arm, after the sweeps")
    args = parser.parse_args(argv)
    require_cuda()
    signal.signal(signal.SIGTERM, _terminate)
    env = dict(os.environ)
    env.pop("TRITON_GRPC_URL", None)  # talk only to the server this script starts
    env.pop("TRITON_LOG_VERBOSE", None)  # verbose logging is off for measurements
    running = subprocess.check_output(["docker", "ps", "--format", "{{.Names}}"], text=True).split()
    if any(name in CONTAINERS or name.startswith("clipstral-ort-") for name in running):
        sys.exit("ERROR: a Clipstral server is already running; stop it first (`make stop`).")
    idle = gpu_used_mib()
    if idle > BUSY_MIB:
        sys.exit(f"ERROR: {idle} MiB of GPU memory is already in use before any server starts; something else "
                 "is using the GPU. Not competing with it.")
    try:
        if not REFERENCE.exists():
            REFERENCE.parent.mkdir(parents=True, exist_ok=True)
            run([sys.executable, ROOT / "scripts/parity.py", "--write-reference", REFERENCE], env=env)
        if args.diagnostic:
            diagnostic(env)
            log.info("diagnostic complete: %s", DIAGNOSTICS)
            return 0
        for pair, order in enumerate(ORDERS[: args.pairs], start=1):
            for round_no in range(1, MAX_ROUNDS + 1):
                if not any(pending(SWEEPS, pair, arm) for arm in order):
                    break
                for arm in order:
                    for attempt in range(1, MAX_ATTEMPTS + 1):
                        if not pending(SWEEPS, pair, arm) or session(SWEEPS, pair, arm, round_no, env, attempt):
                            break
                    else:
                        sys.exit(f"ERROR: pair {pair} {arm} was contaminated {MAX_ATTEMPTS} times; the GPU is shared")
            else:
                if any(pending(SWEEPS, pair, arm) for arm in order):
                    sys.exit(f"ERROR: pair {pair} still has rates to run after {MAX_ROUNDS} rounds")
    finally:
        stop_servers()
    log.info("sweeps complete: %s", SWEEPS)
    return 0


if __name__ == "__main__":
    sys.exit(main())
