"""CPU-only checks for split-phase parity diagnostics."""

import json
import sys
import types

import pytest

import parity


def _fixture(monkeypatch, tmp_path, *, text=None, retrieval_mismatch=False):
    np = pytest.importorskip("numpy")
    image_ids = [{"name": f"image_{i:02d}.jpg", "sha256": str(i)} for i in range(16)]
    monkeypatch.setattr(parity, "_image_data", lambda: ([b""] * 16, image_ids))
    # The first eight image vectors select matching one-hot retrieval captions.
    ref_captions = np.eye(8, dtype=np.float32)
    if retrieval_mismatch:
        ref_captions[1, :2] = [0.99995, (1.0 - 0.99995**2) ** 0.5]
    ref_images = np.zeros((16, 8), dtype=np.float32)
    ref_images[:, 0] = 1.0
    for idx, vector in zip(parity.RETRIEVAL, ref_captions):
        ref_images[idx] = vector
    ref = {"version": 1, "texts": ["short", "medium", "long"],
           "framed_ids": [[1] * 15 + [2], [1] * 63 + [2], [1] * 127 + [2]],
           "framed_lengths": [16, 64, 128],
           "captions": list(parity.RETRIEVAL.values()), "image_identities": image_ids,
           "reference": {"text": np.eye(8, dtype=np.float32)[:3].tolist(), "captions": ref_captions.tolist(),
                         "image": ref_images.tolist()}}
    reference_path = tmp_path / "reference.json"
    reference_path.write_text(json.dumps(ref))
    output_path = tmp_path / "diagnostic.json"
    text_out = np.eye(8, dtype=np.float32)[:3] if text is None else np.asarray(text, dtype=np.float32)
    caption_out = ref_captions.copy()
    image_out = ref_images.copy()
    if retrieval_mismatch:
        image_out[next(iter(parity.RETRIEVAL))] = ref_captions[1]

    class FakeClient:
        pass

    def fake_texts(_client, items):
        assert len(items) == 1
        if items[0] in ref["texts"]:
            return np.stack([text_out[ref["texts"].index(item)] for item in items])
        return np.stack([caption_out[ref["captions"].index(item)] for item in items])

    image_cursor = {"index": 0}

    def fake_images(_client, items):
        assert len(items) == 1
        start = image_cursor["index"]
        image_cursor["index"] += len(items)
        return image_out[start:start + len(items)]

    fake = types.SimpleNamespace(connect=lambda: FakeClient(),
                                 embed_texts=fake_texts,
                                 embed_images=fake_images)
    monkeypatch.setitem(sys.modules, "triton_io", fake)
    class FakeTokenizer:
        @classmethod
        def from_file(cls, _path):
            return cls()

        def encode(self, value, add_special_tokens=False):
            lengths = {"short": 14, "medium": 62, "long": 126}
            return types.SimpleNamespace(ids=[1] * lengths[value])

    monkeypatch.setitem(sys.modules, "tokenizers", types.SimpleNamespace(Tokenizer=FakeTokenizer))
    return reference_path, output_path


def test_reference_check_passes_and_reports_all_text_and_image_cosines(monkeypatch, tmp_path):
    reference, output = _fixture(monkeypatch, tmp_path)
    assert parity.check_reference(reference, output) == 0
    report = json.loads(output.read_text())
    assert report["passed"] is True
    assert report["cosine_vs_fp32"]["triton_text"]["n"] == 11
    assert report["cosine_vs_fp32"]["triton_image"]["n"] == 16


def test_reference_check_fails_low_cosine(monkeypatch, tmp_path):
    np = pytest.importorskip("numpy")
    reference, output = _fixture(monkeypatch, tmp_path, text=np.ones((3, 8), dtype=np.float32))
    assert parity.check_reference(reference, output) == 1
    assert "triton text" in " ".join(json.loads(output.read_text())["failures"])


def test_reference_check_fails_when_an_embedding_row_has_the_wrong_width(monkeypatch, tmp_path):
    np = pytest.importorskip("numpy")
    # a width-1 row would broadcast against the reference row and score a cosine of 1
    reference, output = _fixture(monkeypatch, tmp_path, text=np.ones((3, 1), dtype=np.float32))
    assert parity.check_reference(reference, output) == 1
    report = json.loads(output.read_text())
    assert report["passed"] is False and any("shape" in failure for failure in report["failures"])


def test_reference_check_fails_when_the_saved_reference_has_a_malformed_shape(monkeypatch, tmp_path):
    np = pytest.importorskip("numpy")
    reference, output = _fixture(monkeypatch, tmp_path)
    data = json.loads(reference.read_text())
    data["reference"]["text"] = np.ones((3, 1), dtype=np.float32).tolist()  # reference row of width 1
    reference.write_text(json.dumps(data))
    assert parity.check_reference(reference, output) == 1
    assert any("shape" in failure for failure in json.loads(output.read_text())["failures"])


def test_reference_check_fails_nan(monkeypatch, tmp_path):
    np = pytest.importorskip("numpy")
    bad = np.eye(8, dtype=np.float32)[:3]
    bad[0, 0] = np.nan
    reference, output = _fixture(monkeypatch, tmp_path, text=bad)
    assert parity.check_reference(reference, output) == 1
    report = json.loads(output.read_text())
    assert report["finite"] is False
    assert any("non-finite" in failure for failure in report["failures"])


def test_reference_check_fails_retrieval_mismatch(monkeypatch, tmp_path):
    reference, output = _fixture(monkeypatch, tmp_path, retrieval_mismatch=True)
    assert parity.check_reference(reference, output) == 1
    report = json.loads(output.read_text())
    assert report["retrieval"]["triton_matches_fp32"] is False
    assert report["failures"] == ["triton retrieval top-1 differs from the fp32 reference"]


def test_reference_text_cases_use_the_serving_framing(monkeypatch):
    class WordTokenizer:
        @classmethod
        def from_file(cls, _path):
            return cls()

        def encode(self, value, add_special_tokens):
            assert add_special_tokens is False
            return types.SimpleNamespace(ids=[42] * len(value.split()))

    monkeypatch.setitem(sys.modules, "tokenizers", types.SimpleNamespace(Tokenizer=WordTokenizer))
    texts, ids = parity._framed_cases()
    assert [len(row) for row in ids] == [16, 64, 128]
    for text, row in zip(texts, ids):
        assert row == parity._load_text_pre().frame_ids([42] * len(text.split()))
