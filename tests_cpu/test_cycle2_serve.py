"""CPU-only checks for isolated ONNX Runtime repository staging."""

import os
import shutil
import subprocess
from pathlib import Path

import pytest

DEMO = Path(__file__).resolve().parents[1]
# The pin the launch tests expect, written out here so regenerating results/env.json cannot move it. Changing the
# pin in serve.sh means changing it here too, on purpose.
TRITON_IMAGE = "nvcr.io/nvidia/tritonserver:26.07-py3"
TRITON_DIGEST = "sha256:f76300c73eba7dd4c67183210c10b3fef67fb9aa2c18f150cb916387078442f0"


@pytest.mark.parametrize("launch", [False, True])
def test_stage_ort_copies_preprocessing_ensembles_and_onnx_sidecars(tmp_path, launch):
    root = tmp_path / "demo"
    (root / "scripts").mkdir(parents=True)
    shutil.copy2(DEMO / "scripts" / "serve.sh", root / "scripts" / "serve.sh")
    repo = root / "triton" / "model_repository"
    repo.mkdir(parents=True)
    for name in ("text_pre", "image_pre", "text_embed", "image_embed", "text_trt", "image_trt"):
        shutil.copytree(DEMO / "triton" / "model_repository" / name, repo / name)
    model = root / "models" / "Mistral-Multimodal-Embed-1B"
    model.mkdir(parents=True)
    tokenizer = b'{"version":"fixture tokenizer"}'
    (model / "tokenizer.json").write_bytes(tokenizer)
    onnx = root / "models" / "onnx"
    onnx.mkdir(parents=True)
    (onnx / "text.onnx").write_bytes(b"text graph")
    (onnx / "image.onnx").write_bytes(b"image graph")
    (onnx / "text.onnx.data").write_bytes(b"text weights")
    (onnx / "image.onnx.data").write_bytes(b"image weights")
    staged = tmp_path / "staged"
    staged.mkdir()

    if launch:
        commands = tmp_path / "docker-args"
        bin_dir = tmp_path / "bin"
        bin_dir.mkdir()
        (bin_dir / "docker").write_text('#!/bin/bash\nprintf "%s\\n" "$@" >> "$DOCKER_ARGS"\n')
        (bin_dir / "curl").write_text("#!/bin/bash\nexit 0\n")
        for command in bin_dir.iterdir():
            command.chmod(0o755)
        env = dict(os.environ, PATH=f"{bin_dir}:{os.environ['PATH']}", DOCKER_ARGS=str(commands))
        env.pop("TRITON_LOG_VERBOSE", None)  # an inherited setting would turn verbose logging on
        subprocess.run([str(root / "scripts" / "serve.sh"), "--ort", str(staged)], env=env, check=True)
        args = commands.read_text().splitlines()
        assert f"TRITON_BASE={TRITON_IMAGE}@{TRITON_DIGEST}" in args
        assert args[args.index("--gpus") + 1] == "device=0"
        assert "--log-verbose=0" in args  # verbose logging stays off outside the spike
        assert "--load-model=text_ort" in args and "--load-model=image_ort" in args
    else:
        subprocess.run([str(root / "scripts" / "serve.sh"), "--stage-ort", str(staged)], check=True)

    assert sorted(p.name for p in staged.iterdir()) == [
        "image_embed", "image_ort", "image_pre", "text_embed", "text_ort", "text_pre"
    ]
    for model in ("text_pre", "image_pre", "text_embed", "image_embed", "text_ort", "image_ort"):
        assert (staged / model / "config.pbtxt").is_file()
    assert (staged / "text_pre" / "1" / "model.py").is_file()
    assert (staged / "text_pre" / "1" / "tokenizer.json").read_bytes() == tokenizer
    assert 'model_name: "text_ort"' in (staged / "text_embed" / "config.pbtxt").read_text()
    assert 'model_name: "image_ort"' in (staged / "image_embed" / "config.pbtxt").read_text()
    assert (staged / "text_ort" / "1" / "text.onnx").read_bytes() == b"text graph"
    assert (staged / "image_ort" / "1" / "image.onnx").read_bytes() == b"image graph"
    assert (staged / "text_ort" / "1" / "text.onnx.data").read_bytes() == b"text weights"
    assert (staged / "image_ort" / "1" / "image.onnx.data").read_bytes() == b"image weights"
    for model_name, native_name in (("text_ort", "text_trt"), ("image_ort", "image_trt")):
        staged_config = (staged / model_name / "config.pbtxt").read_text()
        native_config = (DEMO / "triton" / "model_repository" / native_name / "config.pbtxt").read_text()
        for line in ("max_batch_size", "input", "output", "instance_group", "dynamic_batching"):
            assert line in staged_config
        assert 'platform: "onnxruntime_onnx"' in staged_config
        assert 'kind: KIND_GPU count: 1' in staged_config
        normalized = staged_config.replace(f'name: "{model_name}"\n', "")
        normalized = normalized.replace('platform: "onnxruntime_onnx"\n', "")
        normalized = normalized.replace(f'default_model_filename: "{model_name[:-4]}.onnx"\n', "")
        native_normalized = native_config.replace(f'name: "{native_name}"\n', "")
        native_normalized = native_normalized.replace('platform: "tensorrt_plan"\n', "")
        assert normalized == native_normalized
    assert not (DEMO / "triton" / "model_repository" / "text_ort").exists()
    assert (DEMO / "triton" / "model_repository" / "text_trt" / "configs" / "ort.pbtxt").is_file()


def test_stage_ort_rejects_nonempty_directory(tmp_path):
    root = tmp_path / "demo"
    (root / "scripts").mkdir(parents=True)
    shutil.copy2(DEMO / "scripts" / "serve.sh", root / "scripts" / "serve.sh")
    target = tmp_path / "occupied"
    target.mkdir()
    (target / "keep").touch()
    result = subprocess.run([str(root / "scripts" / "serve.sh"), "--stage-ort", str(target)], capture_output=True)
    assert result.returncode == 2
    assert b"existing empty directory" in result.stderr
    assert (target / "keep").exists()


def test_stage_ort_rejects_missing_sidecar_before_mutating(tmp_path):
    root = tmp_path / "demo"
    (root / "scripts").mkdir(parents=True)
    shutil.copy2(DEMO / "scripts" / "serve.sh", root / "scripts" / "serve.sh")
    for name in ("text_pre", "image_pre", "text_embed", "image_embed", "text_trt", "image_trt"):
        shutil.copytree(DEMO / "triton" / "model_repository" / name,
                        root / "triton" / "model_repository" / name)
    model = root / "models" / "Mistral-Multimodal-Embed-1B"
    model.mkdir(parents=True)
    (model / "tokenizer.json").write_bytes(b"tokenizer")
    onnx = root / "models" / "onnx"
    onnx.mkdir()
    for name in ("text", "image"):
        (onnx / f"{name}.onnx").write_bytes(b"graph")
        if name == "text":
            (onnx / f"{name}.onnx.data").write_bytes(b"weights")
    target = tmp_path / "staged"
    target.mkdir()

    result = subprocess.run([str(root / "scripts" / "serve.sh"), "--stage-ort", str(target)], capture_output=True)

    assert result.returncode != 0
    assert "image.onnx.data" in result.stderr.decode()
    assert not any(target.iterdir())


def test_native_server_launch_pins_the_same_digest_and_keeps_verbose_logging_off(tmp_path):
    root = tmp_path / "demo"
    (root / "scripts").mkdir(parents=True)
    shutil.copy2(DEMO / "scripts" / "serve.sh", root / "scripts" / "serve.sh")
    repo = root / "triton" / "model_repository"
    for name in ("text_pre", "text_trt", "image_trt"):
        (repo / name / "1").mkdir(parents=True)
    for enc in ("text_trt", "image_trt"):
        (repo / enc / "1" / "model.plan").write_bytes(b"plan")
    model = root / "models" / "Mistral-Multimodal-Embed-1B"
    model.mkdir(parents=True)
    (model / "tokenizer.json").write_bytes(b"{}")
    bin_dir, commands = tmp_path / "bin", tmp_path / "docker-args"
    bin_dir.mkdir()
    (bin_dir / "docker").write_text('#!/bin/bash\nprintf "%s\\n" "$@" >> "$DOCKER_ARGS"\n')
    (bin_dir / "curl").write_text("#!/bin/bash\nexit 0\n")
    (bin_dir / "nvidia-smi").write_text("#!/bin/bash\necho 3400\n")
    for command in bin_dir.iterdir():
        command.chmod(0o755)
    env = dict(os.environ, PATH=f"{bin_dir}:{os.environ['PATH']}", DOCKER_ARGS=str(commands))
    env.pop("TRITON_LOG_VERBOSE", None)
    subprocess.run([str(root / "scripts" / "serve.sh")], env=env, check=True)
    args = commands.read_text().splitlines()
    assert f"TRITON_BASE={TRITON_IMAGE}@{TRITON_DIGEST}" in args
    assert "--log-verbose=0" in args


def staging_root(tmp_path):
    root = tmp_path / "demo"
    (root / "scripts").mkdir(parents=True)
    shutil.copy2(DEMO / "scripts" / "serve.sh", root / "scripts" / "serve.sh")
    return root


def test_stage_ort_rejects_a_symlink_to_a_populated_directory(tmp_path):
    root = staging_root(tmp_path)
    real = tmp_path / "occupied"
    real.mkdir()
    (real / "keep").write_text("precious")
    link = tmp_path / "link"
    link.symlink_to(real)
    result = subprocess.run([str(root / "scripts" / "serve.sh"), "--stage-ort", str(link)], capture_output=True)
    assert result.returncode == 2
    assert b"existing empty directory" in result.stderr
    assert sorted(p.name for p in real.iterdir()) == ["keep"] and (real / "keep").read_text() == "precious"


def test_stage_ort_stages_into_the_real_directory_behind_a_symlink_to_an_empty_one(tmp_path):
    root = staging_root(tmp_path)
    real = tmp_path / "empty"
    real.mkdir()
    link = tmp_path / "link"
    link.symlink_to(real)
    # the fixture has no repository, so staging stops at the missing assets; the empty check has passed by then
    result = subprocess.run([str(root / "scripts" / "serve.sh"), "--stage-ort", str(link)], capture_output=True)
    assert result.returncode == 1 and b"required ORT asset missing" in result.stderr
