"""Regenerate the cycle 2 summary from the saved sweeps (CPU only, no server needed).

Reads results/cycle2/sweeps/pair*/KIND/ARM/rate_*.json (one summary per replayed rate), the per-session parity
and provenance records, the feasibility evidence and placement, and writes results/cycle2/summary.csv and
summary.json. Ceilings are the highest passing rate per arm; throughput is completions over elapsed time
including the final drain at that rate. Each pair's ratio is native over ORT for text (claim 1, threshold 1.20)
and ORT over native for images (claim 2, threshold 0.90). Claims are judged on the median paired ratio and a
split across pairs is reported. A ratio whose numerator or denominator is only a bound is marked as such, and
a pair where an arm passed no rate has no numeric ratio: it is unbounded (text, ORT passed none) or zero (image,
ORT passed none) and is judged against the threshold as such, but only when that arm ran and missed at every
rate. An arm with no results at all, or only client-limited points, has no usable data: the pair is
"inconclusive" and so is the claim. The threshold is tested on the unrounded ratio; rounding is for display.

    scripts/report_cycle2.py [SWEEPS_DIR]
"""

import csv
import json
import statistics
import sys
from pathlib import Path

import replay
from common import RESULTS, write_json

KINDS = ("text", "image")
ARMS = ("native", "ort")
CLAIMS = {"text": {"name": "claim 1", "ratio": "native / ort", "threshold": 1.20, "target_p95_ms": 20.0},
          "image": {"name": "claim 2", "ratio": "ort / native", "threshold": 0.90, "target_p95_ms": 75.0}}
FIELDS = ["pair", "kind", "arm", "best_passing_rate", "first_failing_rate", "limit", "bounded", "embeddings_per_s",
          "p95_ms", "p95_ms_by_bucket", "lag_p99_ms", "mean_batch", "vram_peak_mib", "rates_run", "failed_points"]


def mean_batch(counts: dict) -> float | None:
    executions = sum(counts.values())
    return round(sum(int(size) * n for size, n in counts.items()) / executions, 2) if executions else None


def arm_row(kind_dir: Path, pair: int, kind: str, arm: str) -> dict:
    verdicts = replay.load_verdicts(kind_dir, (arm,))[arm]
    best, first_stop, limit = replay.capped_bracket(kind_dir, arm)
    row = {"pair": pair, "kind": kind, "arm": arm, "best_passing_rate": best, "first_failing_rate": first_stop,
           "limit": limit, "bounded": first_stop is None or limit or best is None,
           "rates_run": sorted(verdicts), "failed_points": sorted(r for r, v in verdicts.items() if v != "pass")}
    if best is None:
        row.update(embeddings_per_s=None, p95_ms=None, p95_ms_by_bucket=None, lag_p99_ms=None, mean_batch=None,
                   vram_peak_mib=None)
        return row
    point = replay.best_passing(kind_dir, arm)
    stats = point["stats"]
    row.update(embeddings_per_s=stats["embeddings_per_s"], p95_ms=stats["p95_ms"],
               p95_ms_by_bucket=stats["p95_ms_by_bucket"], lag_p99_ms=stats["lag_p99_ms"],
               mean_batch=mean_batch(stats["batch_counts"]), vram_peak_mib=point["vram_peak_mib"])
    return row


def ran_and_missed_everywhere(verdicts: dict) -> bool:
    """True when the arm ran at least one rate and every rate missed (its ceiling is below the lowest rate run)."""
    return bool(verdicts) and all(v == "miss" for v in verdicts.values())


def pair_ratio(kind: str, native: dict, ort: dict, verdicts: dict) -> dict:
    """The claim's ratio for one pair; `verdicts` is {arm: {rate: verdict}} as saved.

    When one arm passed no rate there is no ratio. If that arm ran and missed at every rate, the arm that should
    be larger passing gives an unbounded ratio (text: native over ORT) and the arm that should be larger passing
    none gives zero (image: ORT over native); both are judged against the threshold, never as a number. If it has
    no results or only client-limited points, nothing is known about it: the pair is inconclusive. With neither
    arm passing, the pair has no outcome. The exact ratio rides along under `_exact`; `ratio` is rounded for display.
    """
    num, den = (native, ort) if kind == "text" else (ort, native)
    if num["embeddings_per_s"] is not None and den["embeddings_per_s"] is not None:
        exact = num["embeddings_per_s"] / den["embeddings_per_s"]
        return {"ratio": round(exact, 3), "_exact": exact, "outcome": "ratio",
                "reason": None, "bounded": bool(num["bounded"] or den["bounded"])}
    if num["embeddings_per_s"] is None and den["embeddings_per_s"] is None:
        unknown = [arm for arm in ("native", "ort") if not ran_and_missed_everywhere(verdicts[arm])]
        if unknown:
            return {"ratio": None, "outcome": "inconclusive", "bounded": True,
                    "reason": f"neither arm passed a rate and {' and '.join(unknown)} has no usable data"}
        return {"ratio": None, "outcome": None, "reason": "neither arm passed a rate", "bounded": True}
    failed = den if num["embeddings_per_s"] is not None else num
    if not ran_and_missed_everywhere(verdicts[failed["arm"]]):
        return {"ratio": None, "outcome": "inconclusive", "bounded": True,
                "reason": f"{failed['arm']} has no usable data (no results, or only client-limited points)"}
    return {"ratio": None, "outcome": "unbounded" if failed is den else "zero", "bounded": True,
            "reason": f"{failed['arm']} passed no rate; the lowest it ran was {min(failed['rates_run'], default=0):g}/s"}


def verdict(kind: str, ratios: list[dict]) -> dict:
    claim = CLAIMS[kind]
    out = {**claim, "pair_ratios": [r["ratio"] for r in ratios], "pair_outcomes": [r["outcome"] for r in ratios]}
    inconclusive = [r["reason"] for r in ratios if r["outcome"] == "inconclusive"]
    # an unbounded ratio stands in as infinity and a zero ratio as 0, so the median and the threshold work as usual;
    # a ratio enters unrounded, so 1.1996 does not pass as 1.20
    values = [r.get("_exact", r["ratio"]) if r["outcome"] == "ratio" else float("inf") if r["outcome"] == "unbounded" else 0.0
              for r in ratios if r["outcome"] in ("ratio", "unbounded", "zero")]
    out["pairs_with_ratio"] = sum(r["outcome"] == "ratio" for r in ratios)
    if not values:
        text = "inconclusive: " + inconclusive[0] if inconclusive else "no verdict: no pair has a ratio or an outcome"
        return {**out, "median": None, "range": None, "verdict": text}
    median = statistics.median(values)
    holds = [v >= claim["threshold"] for v in values]
    finite = lambda v: None if v == float("inf") else round(v, 3)  # noqa: E731 - JSON has no infinity
    out.update(median=finite(median), median_unbounded=median == float("inf"),
               range=[finite(min(values)), finite(max(values))], pairs_meeting_threshold=sum(holds),
               split=len(set(holds)) > 1)
    out["verdict"] = "holds" if median >= claim["threshold"] else "falsified"
    notes = []
    if inconclusive:  # a pair that says nothing about an arm cannot be averaged away
        out["verdict"] = "inconclusive"
        notes.append(f"{len(inconclusive)} pair(s) are inconclusive ({inconclusive[0]}); the verdict of the others would be "
                     f"{'holds' if median >= claim['threshold'] else 'falsified'}")
    if any(r["bounded"] for r in ratios):
        notes.append("at least one ceiling in these ratios is a bound, not a bracketed 5% ceiling")
    unmeasured = [r["reason"] for r in ratios if r["outcome"] in ("unbounded", "zero")]
    if unmeasured:
        notes.append(f"{len(unmeasured)} pair(s) have no numeric ratio ({unmeasured[0]})")
    if out["split"]:
        notes.append("The pairs disagree on the threshold.")
    if notes:
        out["note"] = "; ".join(notes)
    return out


def summarise(sweeps: Path) -> dict:
    pairs = sorted(int(p.name[4:]) for p in sweeps.glob("pair[0-9]*") if p.is_dir())
    rows, ratios = [], {kind: [] for kind in KINDS}
    for pair in pairs:
        for kind in KINDS:
            kind_dir = sweeps / f"pair{pair}" / kind
            if not kind_dir.is_dir():
                continue
            by_arm = {arm: arm_row(kind_dir, pair, kind, arm) for arm in ARMS}
            rows += list(by_arm.values())
            verdicts = replay.load_verdicts(kind_dir)
            cap = replay.shared_cap(verdicts)  # a miss at or above the shared cap says nothing: the other arm never ran there
            usable = {arm: {r: v for r, v in results.items() if r < cap} for arm, results in verdicts.items()}
            ratios[kind].append({"pair": pair, **pair_ratio(kind, by_arm["native"], by_arm["ort"], usable)})
    saved = {kind: [{k: v for k, v in r.items() if k != "_exact"} for r in ratios[kind]] for kind in KINDS}
    return {"pairs": pairs, "rows": rows, "ratios": saved,
            "claims": {kind: verdict(kind, ratios[kind]) for kind in KINDS if ratios[kind]},
            "gates": gates(sweeps)}


def gates(sweeps: Path) -> dict:
    """Parity and provenance evidence saved with each session, plus the feasibility evidence."""
    out = {"sessions": []}
    for path in sorted(sweeps.glob("pair*/*_session.json")):
        session = json.loads(path.read_text())
        parity_path = path.with_name(path.name.replace("_session.json", "_parity.json"))
        parity = json.loads(parity_path.read_text()) if parity_path.exists() else None
        out["sessions"].append({"pair": session["pair"], "arm": session["arm"], "round": session["round"],
                                "parity_exit_code": session.get("parity_exit_code"),
                                "parity_passed": None if parity is None else parity["passed"],
                                "cosine_vs_fp32": None if parity is None else parity["cosine_vs_fp32"],
                                "retrieval_matches_fp32": None if parity is None else parity["retrieval"].get("triton_matches_fp32"),
                                "provenance": session.get("provenance"), "device_idle_mib": session.get("device_idle_mib"),
                                "device_peak_mib": session.get("device_peak_mib")})
    out["contaminated_sessions"] = len(list(sweeps.glob("pair*/contaminated/*/session.json")))
    feasibility = sweeps.parent / "feasibility"
    for name in ("evidence", "placement"):
        if (feasibility / f"{name}.json").exists():
            out[name] = json.loads((feasibility / f"{name}.json").read_text())
    return out


def write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({k: json.dumps(v) if isinstance(v, (dict, list)) else v for k, v in row.items()})


def main(argv=None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    sweeps = Path(args[0]) if args else RESULTS / "cycle2" / "sweeps"
    if not sweeps.is_dir() or not list(sweeps.glob("pair*")):
        sys.exit(f"ERROR: no sweeps under {sweeps}; run `make cycle2-bench` first.")
    summary = summarise(sweeps)
    write_csv(sweeps.parent / "summary.csv", summary["rows"])
    write_json(sweeps.parent / "summary.json", summary)
    for kind, claim in summary["claims"].items():
        print(f"{claim['name']} ({kind}): median {claim['ratio']} = {claim['median'] if not claim.get('median_unbounded') else 'unbounded'} range {claim['range']} "
              f"-> {claim['verdict']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
