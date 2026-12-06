"""CPU-only checks for the cycle 2 summary: ceilings, paired ratios, medians, bounds and claim verdicts."""

import csv
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import replay  # noqa: E402
import report_cycle2  # noqa: E402


def put(root, pair, kind, arm, rate, verdict, tput=None, p95=10.0, counts=None, vram=5000):
    path = root / f"pair{pair}" / kind / arm / f"rate_{replay.rate_name(rate)}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    stats = {"verdict": verdict, "embeddings_per_s": tput if tput is not None else rate, "p95_ms": p95,
             "p95_ms_by_bucket": {"16": p95}, "lag_p99_ms": 0.4, "batch_counts": counts or {"1": 6, "4": 6}}
    path.write_text(json.dumps({"rate": rate, "arm": arm, "kind": kind, "vram_peak_mib": vram, "stats": stats}))


def sweep(root, pair, kind, native, ort):
    """native / ort: {rate: (verdict, embeddings_per_s)}"""
    for arm, points in (("native", native), ("ort", ort)):
        for rate, (verdict, tput) in points.items():
            put(root, pair, kind, arm, rate, verdict, tput)


def test_ceiling_is_the_highest_passing_rate_below_the_first_miss_with_its_own_throughput(tmp_path):
    sweep(tmp_path, 1, "text", {30: ("pass", 29.5), 60: ("pass", 59.0), 120: ("miss", 90.0), 240: ("pass", 200.0)},
          {30: ("pass", 30.0), 60: ("miss", 40.0)})
    row = report_cycle2.arm_row(tmp_path / "pair1" / "text", 1, "text", "native")
    assert row["best_passing_rate"] == 60 and row["first_failing_rate"] == 120 and row["embeddings_per_s"] == 59.0
    assert row["failed_points"] == [120] and row["mean_batch"] == 2.5 and row["bounded"] is False


def test_unbracketed_and_client_limited_ceilings_are_marked_as_bounds(tmp_path):
    sweep(tmp_path, 1, "text", {30: ("pass", 30.0), 60: ("pass", 60.0)}, {30: ("pass", 30.0), 60: ("client_limit", 0)})
    assert report_cycle2.arm_row(tmp_path / "pair1" / "text", 1, "text", "native")["bounded"] is True
    ort = report_cycle2.arm_row(tmp_path / "pair1" / "text", 1, "text", "ort")
    assert ort["limit"] is True and ort["bounded"] is True


def test_neither_arm_passing_gives_no_ratio_no_outcome_and_no_division_by_zero(tmp_path):
    sweep(tmp_path, 1, "text", {30: ("miss", 1.0)}, {30: ("miss", 1.0)})
    summary = report_cycle2.summarise(tmp_path)
    assert summary["ratios"]["text"][0]["ratio"] is None and summary["ratios"]["text"][0]["outcome"] is None
    assert summary["claims"]["text"]["verdict"].startswith("no verdict")


def test_text_arm_with_no_passing_rate_is_an_unbounded_ratio_that_meets_the_threshold(tmp_path):
    sweep(tmp_path, 1, "text", {30: ("pass", 30.0), 300: ("pass", 300.0), 330: ("miss", 1.0)},
          {30: ("miss", 1.0), 15: ("miss", 1.0)})
    pair = report_cycle2.summarise(tmp_path)["ratios"]["text"][0]
    assert pair["ratio"] is None and pair["outcome"] == "unbounded" and "passed no rate" in pair["reason"]
    claim = report_cycle2.summarise(tmp_path)["claims"]["text"]
    assert claim["verdict"] == "holds" and claim["median"] is None and claim["median_unbounded"] is True
    json.dumps(claim, allow_nan=False)  # no infinity leaks into the saved JSON


def test_image_arm_with_no_passing_rate_is_a_zero_ratio_that_falsifies(tmp_path):
    sweep(tmp_path, 1, "image", {10: ("pass", 10.0), 100: ("pass", 100.0), 115: ("miss", 1.0)},
          {10: ("miss", 1.0), 5: ("miss", 1.0)})
    claim = report_cycle2.summarise(tmp_path)["claims"]["image"]
    assert claim["pair_outcomes"] == ["zero"] and claim["median"] == 0.0 and claim["verdict"] == "falsified"


def test_mixed_exact_and_unbounded_pairs_use_the_median_and_report_the_split(tmp_path):
    sweep(tmp_path, 1, "text", {30: ("pass", 30.0), 60: ("miss", 1.0)}, {30: ("miss", 1.0)})  # unbounded
    sweep(tmp_path, 2, "text", {30: ("pass", 110.0), 60: ("miss", 1.0)}, {30: ("pass", 100.0), 60: ("miss", 1.0)})  # 1.1
    sweep(tmp_path, 3, "text", {30: ("pass", 130.0), 60: ("miss", 1.0)}, {30: ("pass", 100.0), 60: ("miss", 1.0)})  # 1.3
    claim = report_cycle2.summarise(tmp_path)["claims"]["text"]
    assert claim["median"] == 1.3 and claim["verdict"] == "holds" and claim["split"] is True
    assert claim["pairs_meeting_threshold"] == 2 and claim["range"] == [1.1, None]


def test_claims_use_the_median_paired_ratio_in_the_right_direction(tmp_path):
    # text: native over ORT per pair 1.25, 1.10, 1.30 -> median 1.25 holds although one pair is below 1.20
    for pair, (n, o) in enumerate([(125.0, 100.0), (110.0, 100.0), (130.0, 100.0)], start=1):
        sweep(tmp_path, pair, "text", {30: ("pass", n), 60: ("miss", 0)}, {30: ("pass", o), 60: ("miss", 0)})
    # image: ORT over native 0.95, 0.80, 0.85 -> median 0.85 falsifies claim 2
    for pair, (n, o) in enumerate([(100.0, 95.0), (100.0, 80.0), (100.0, 85.0)], start=1):
        sweep(tmp_path, pair, "image", {10: ("pass", n), 20: ("miss", 0)}, {10: ("pass", o), 20: ("miss", 0)})
    claims = report_cycle2.summarise(tmp_path)["claims"]
    assert claims["text"]["median"] == 1.25 and claims["text"]["verdict"] == "holds"
    assert claims["text"]["split"] is True and claims["text"]["pairs_meeting_threshold"] == 2
    assert "disagree" in claims["text"]["note"]
    assert claims["text"]["range"] == [1.1, 1.3]
    assert claims["image"]["median"] == 0.85 and claims["image"]["verdict"] == "falsified"
    assert claims["image"]["split"] is True


def test_threshold_is_inclusive(tmp_path):
    sweep(tmp_path, 1, "text", {30: ("pass", 120.0), 60: ("miss", 0)}, {30: ("pass", 100.0), 60: ("miss", 0)})
    claim = report_cycle2.summarise(tmp_path)["claims"]["text"]
    assert claim["verdict"] == "holds" and claim["pairs_meeting_threshold"] == 1 and claim["split"] is False


def test_main_writes_csv_and_json_and_refuses_an_empty_tree(tmp_path, capsys):
    with pytest.raises(SystemExit):
        report_cycle2.main([str(tmp_path / "missing")])
    sweeps = tmp_path / "sweeps"
    sweep(sweeps, 1, "text", {30: ("pass", 30.0), 60: ("miss", 0)}, {30: ("pass", 20.0), 60: ("miss", 0)})
    assert report_cycle2.main([str(sweeps)]) == 0
    rows = list(csv.DictReader((tmp_path / "summary.csv").open()))
    assert [(r["arm"], r["best_passing_rate"]) for r in rows] == [("native", "30.0"), ("ort", "30.0")]
    assert json.loads((tmp_path / "summary.json").read_text())["claims"]["text"]["median"] == 1.5
    assert "claim 1" in capsys.readouterr().out


def test_gates_collect_parity_provenance_and_count_contaminated_sessions(tmp_path):
    sweeps = tmp_path / "sweeps"
    pair = sweeps / "pair1"
    (pair / "contaminated" / "ort_round1_attempt1").mkdir(parents=True)
    (pair / "contaminated" / "ort_round1_attempt1" / "session.json").write_text("{}")
    (pair / "native_round1_session.json").write_text(json.dumps(
        {"pair": 1, "arm": "native", "round": 1, "parity_exit_code": 0, "provenance": {"plans": {"a": "x"}}}))
    (pair / "native_round1_parity.json").write_text(json.dumps(
        {"passed": True, "cosine_vs_fp32": {"triton_text": {"min": 0.999}}, "retrieval": {"triton_matches_fp32": True}}))
    gates = report_cycle2.gates(sweeps)
    assert gates["contaminated_sessions"] == 1
    assert gates["sessions"][0]["parity_passed"] is True and gates["sessions"][0]["provenance"] == {"plans": {"a": "x"}}


def test_an_arm_with_no_results_or_only_client_limited_points_is_inconclusive_not_unbounded(tmp_path):
    # ORT directory missing: nothing is known about ORT, so claim 1 must not read "holds"
    put(tmp_path, 1, "text", "native", 30, "pass")
    put(tmp_path, 1, "text", "native", 60, "miss")
    (tmp_path / "pair1" / "text" / "ort").mkdir(parents=True)
    claim = report_cycle2.summarise(tmp_path)["claims"]["text"]
    assert claim["pair_outcomes"] == ["inconclusive"] and claim["verdict"].startswith("inconclusive")
    # ORT ran but every point hit the client limit: still no usable data
    sweep(tmp_path, 2, "text", {30: ("pass", 30.0), 60: ("miss", 1.0)}, {30: ("client_limit", 0), 60: ("client_limit", 0)})
    summary = report_cycle2.summarise(tmp_path)
    assert [r["outcome"] for r in summary["ratios"]["text"]][1] == "inconclusive"
    assert summary["claims"]["text"]["verdict"].startswith("inconclusive")
    # the image direction too: a missing native arm must not read as a zero ratio that falsifies
    sweep(tmp_path, 1, "image", {}, {10: ("pass", 10.0), 20: ("miss", 1.0)})
    assert report_cycle2.summarise(tmp_path)["claims"]["image"]["verdict"].startswith("inconclusive")


def test_an_inconclusive_pair_is_not_averaged_away_by_conclusive_ones(tmp_path):
    sweep(tmp_path, 1, "text", {30: ("pass", 130.0), 60: ("miss", 1.0)}, {30: ("pass", 100.0), 60: ("miss", 1.0)})
    sweep(tmp_path, 2, "text", {30: ("pass", 130.0), 60: ("miss", 1.0)}, {30: ("pass", 100.0), 60: ("miss", 1.0)})
    sweep(tmp_path, 3, "text", {30: ("pass", 130.0), 60: ("miss", 1.0)}, {30: ("client_limit", 0)})
    claim = report_cycle2.summarise(tmp_path)["claims"]["text"]
    assert claim["verdict"] == "inconclusive" and "inconclusive" in claim["note"]


def test_the_threshold_is_tested_on_the_unrounded_ratio(tmp_path):
    # 119.96 / 100 = 1.1996, which rounds to 1.2 for display but does not meet the 1.20 threshold
    sweep(tmp_path, 1, "text", {30: ("pass", 119.96), 60: ("miss", 0)}, {30: ("pass", 100.0), 60: ("miss", 0)})
    summary = report_cycle2.summarise(tmp_path)
    claim = summary["claims"]["text"]
    assert summary["ratios"]["text"][0]["ratio"] == 1.2 and "_exact" not in summary["ratios"]["text"][0]
    assert claim["verdict"] == "falsified" and claim["pairs_meeting_threshold"] == 0


def test_a_miss_above_the_shared_client_limit_cap_does_not_make_the_ratio_unbounded(tmp_path):
    # native passes at 30 and is client-limited at 60; ORT only ran 90 (above the cap, so never comparable)
    sweep(tmp_path, 1, "text", {30: ("pass", 30.0), 60: ("client_limit", 0)}, {90: ("miss", 1.0)})
    summary = report_cycle2.summarise(tmp_path)
    assert [r["outcome"] for r in summary["ratios"]["text"]] == ["inconclusive"]
