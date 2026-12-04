"""Triton Python backend: UTF-8 text -> int32 input_ids + attention_mask for the text engine.

Matches the Hugging Face tokenizer: BOS + tokens + EOS, right padding with pad id 11. The ONNX
graph has no EOS assert (the model pools the hidden state at EOS), so this step guarantees it:
truncation keeps the EOS, and every row is checked before it leaves. numpy, tokenizers and
the Triton utilities are imported lazily so the CPU tests can import the framing helpers.
"""

from pathlib import Path

BOS, EOS, PAD = 1, 2, 11
MAX_LEN = 128


def frame_ids(tokens: list[int], max_len: int = MAX_LEN) -> list[int]:
    """BOS + tokens + EOS, truncating the tokens (never the EOS) to fit max_len."""
    return [BOS] + list(tokens)[: max_len - 2] + [EOS]


def pad_batch(rows: list[list[int]]) -> tuple[list[list[int]], list[list[int]]]:
    """Right-pad to the longest row; returns (ids, mask). Raises if any row lacks a final EOS."""
    width = max(len(r) for r in rows)
    ids, mask = [], []
    for i, r in enumerate(rows):
        if not r or r[-1] != EOS:
            raise ValueError(f"row {i} does not end with EOS ({EOS}); the encoder pools at EOS")
        ids.append(r + [PAD] * (width - len(r)))
        mask.append([1] * len(r) + [0] * (width - len(r)))
    return ids, mask


class TritonPythonModel:
    def initialize(self, args):
        from tokenizers import Tokenizer

        self.tok = Tokenizer.from_file(str(Path(__file__).with_name("tokenizer.json")))

    def execute(self, requests):
        import numpy as np
        import triton_python_backend_utils as pb_utils

        responses = []
        for request in requests:
            raw = pb_utils.get_input_tensor_by_name(request, "TEXT").as_numpy().reshape(-1)
            texts = [t.decode("utf-8") if isinstance(t, bytes) else str(t) for t in raw]
            encs = self.tok.encode_batch(texts, add_special_tokens=False)
            ids, mask = pad_batch([frame_ids(e.ids) for e in encs])
            responses.append(pb_utils.InferenceResponse(output_tensors=[
                pb_utils.Tensor("input_ids", np.asarray(ids, dtype=np.int32)),
                pb_utils.Tensor("attention_mask", np.asarray(mask, dtype=np.int32)),
            ]))
        return responses
