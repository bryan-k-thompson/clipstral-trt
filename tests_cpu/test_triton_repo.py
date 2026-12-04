"""The Triton model repository agrees with the shared settings, and text_pre always ends rows with EOS."""

import re

import pytest

import common
from conftest import DEMO, REPO, load_triton_model

text_pre = load_triton_model("text_pre")
image_pre = load_triton_model("image_pre")


def config(name: str) -> str:
    return (REPO / name / "config.pbtxt").read_text()


def test_frame_ids_keeps_eos_when_truncating():
    row = text_pre.frame_ids(list(range(100, 400)), max_len=common.MAX_TEXT_LEN)
    assert len(row) == common.MAX_TEXT_LEN
    assert (row[0], row[-1]) == (text_pre.BOS, text_pre.EOS)


def test_pad_batch_right_pads_after_eos():
    ids, mask = text_pre.pad_batch([text_pre.frame_ids([5]), text_pre.frame_ids([5, 6, 7])])
    assert ids == [[1, 5, 2, 11, 11], [1, 5, 6, 7, 2]]
    assert mask == [[1, 1, 1, 0, 0], [1, 1, 1, 1, 1]]


def test_pad_batch_rejects_a_row_without_eos():
    with pytest.raises(ValueError, match="EOS"):
        text_pre.pad_batch([[1, 5, 2], [1, 5, 6]])


def test_text_pre_matches_model_tokens_and_limits():
    assert (text_pre.BOS, text_pre.EOS, text_pre.PAD) == (1, 2, 11)
    assert text_pre.MAX_LEN == common.MAX_TEXT_LEN


def test_image_pre_matches_shared_preprocessing():
    assert image_pre.SIZE == common.IMAGE_SIZE
    assert image_pre.MEAN == common.IMAGE_MEAN and image_pre.STD == common.IMAGE_STD


@pytest.mark.parametrize("name", ["text_pre", "image_pre", "text_trt", "image_trt", "text_embed", "image_embed"])
def test_every_model_batches_up_to_max_batch(name):
    assert f"max_batch_size: {common.MAX_BATCH}" in config(name)


def test_engine_shapes_match_configs():
    size = common.IMAGE_SIZE
    assert f"dims: [ 3, {size}, {size} ]" in config("image_trt") and f"dims: [ 3, {size}, {size} ]" in config("image_pre")
    for name in ("text_trt", "image_trt"):
        assert f"dims: [ {common.EMBED_DIM} ]" in config(name)
    build = (DEMO / "scripts" / "build_engines.sh").read_text()
    b, s = common.MAX_BATCH, common.MAX_TEXT_LEN
    assert f"input_ids:{b}x{s},attention_mask:{b}x{s}" in build
    assert f"pixel_values:{b}x3x{size}x{size}" in build


@pytest.mark.parametrize("ensemble", ["text_embed", "image_embed"])
def test_ensemble_steps_name_existing_models(ensemble):
    steps = re.findall(r'model_name: "(\w+)"', config(ensemble))
    assert len(steps) == 2
    for step in steps:
        assert (REPO / step / "config.pbtxt").exists()
