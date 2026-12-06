import json

import pytest

import provenance


@pytest.fixture
def tree(tmp_path, monkeypatch):
    onnx, engines, repo = tmp_path / "onnx", tmp_path / "engines", tmp_path / "repo"
    for directory in (onnx, engines):
        directory.mkdir()
    for name in provenance.ONNX_FILES:
        (onnx / name).write_bytes(name.encode())
    for enc in provenance.ENCODERS:
        (engines / f"{enc}.plan").write_bytes(b"plan " + enc.encode())
        (repo / f"{enc}_trt" / "1").mkdir(parents=True)
        (repo / f"{enc}_trt" / "1" / "model.plan").write_bytes(b"plan " + enc.encode())
    monkeypatch.setattr(provenance, "ONNX_DIR", onnx)
    monkeypatch.setattr(provenance, "ENGINE_DIR", engines)
    monkeypatch.setattr(provenance, "RECORD", engines / "provenance.json")
    monkeypatch.setattr(provenance, "write_json", lambda path, data: path.write_text(json.dumps(data)))
    return onnx, repo, tmp_path


def stage_ort(onnx, root):
    staged = root / "ort"
    for enc in provenance.ENCODERS:
        (staged / f"{enc}_ort" / "1").mkdir(parents=True)
        for suffix in ("", ".data"):
            (staged / f"{enc}_ort" / "1" / f"{enc}.onnx{suffix}").write_bytes((onnx / f"{enc}.onnx{suffix}").read_bytes())
    return staged


def test_matching_artifacts_pass_for_both_backends(tree):
    onnx, repo, root = tree
    provenance.record("sha256:abc")
    assert set(provenance.check_native(repo)["plans"]) == {"text.plan", "image.plan"}
    assert set(provenance.check_ort(stage_ort(onnx, root))["onnx"]) == set(provenance.ONNX_FILES)


def test_missing_record_says_plans_lack_provenance(tree):
    _, repo, _ = tree
    with pytest.raises(SystemExit, match="no graph provenance"):
        provenance.check_native(repo)


def test_changed_sidecar_in_the_ort_repository_fails(tree):
    onnx, _, root = tree
    provenance.record()
    staged = stage_ort(onnx, root)
    (staged / "text_ort" / "1" / "text.onnx.data").write_bytes(b"other weights")
    with pytest.raises(SystemExit, match="text.onnx.data does not match"):
        provenance.check_ort(staged)


def test_plan_built_from_another_graph_fails_native_check(tree):
    onnx, repo, _ = tree
    provenance.record()
    (repo / "image_trt" / "1" / "model.plan").write_bytes(b"stale plan")
    with pytest.raises(SystemExit, match="image.plan does not match"):
        provenance.check_native(repo)
    (onnx / "image.onnx").write_bytes(b"re-exported")  # graph changed after the build
    with pytest.raises(SystemExit, match="does not match"):
        provenance.check_native(repo)


def test_record_fails_when_the_onnx_changed_after_the_pre_build_snapshot(tree, tmp_path):
    onnx, _, _ = tree
    before = tmp_path / "before.json"
    provenance.snapshot(before)
    (onnx / "text.onnx.data").write_bytes(b"re-exported during the build")
    with pytest.raises(SystemExit, match="text.onnx.data changed while the engines were building"):
        provenance.record("sha256:abc", before)
    assert not provenance.RECORD.exists()  # no record pairs the plan with the new bytes


def test_record_after_an_unchanged_build_keeps_the_pre_build_hashes(tree, tmp_path):
    before = tmp_path / "before.json"
    hashes = provenance.snapshot(before)
    assert provenance.record("sha256:abc", before)["onnx"] == hashes
    assert json.loads(provenance.RECORD.read_text())["onnx"] == hashes


def test_the_build_script_snapshots_before_trtexec_and_records_against_it():
    build = (provenance.ROOT / "scripts" / "build_engines.sh").read_text()
    assert 0 <= build.index("provenance.py\" snapshot") < build.index("== build text engine")
    assert '--onnx "$ONNX_BEFORE"' in build
