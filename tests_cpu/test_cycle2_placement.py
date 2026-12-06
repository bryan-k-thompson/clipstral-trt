from pathlib import Path
from types import SimpleNamespace as NS

import pytest

import placement

FIXTURE = Path(__file__).parent / "fixtures/ort_placement_excerpt.log"  # excerpt of a real Triton 26.07 ORT log


def node(name, op, inputs, outputs):
    return NS(name=name, op_type=op, input=inputs, output=outputs)


def graph(*nodes, initializers=("one",)):
    return NS(node=list(nodes), initializer=[NS(name=n) for n in initializers])


def test_parse_reads_both_sessions_from_a_real_log():
    image, text = placement.parse_placements(FIXTURE.read_text())
    assert [op for op, _ in image["CPUExecutionProvider"]] == ["Slice", "Slice", "Slice", "Concat"]
    assert ("Conv", "node_Conv_3379") in image["CUDAExecutionProvider"]
    assert ("Squeeze", "node_sym_size_int_10") in text["CPUExecutionProvider"]
    assert ("Gather", "node_embedding") in text["CUDAExecutionProvider"]


EOS = {"eos_id": 2, "constants": {"one": 2}, "text_encoder": True}  # `one` is the Equal's constant in these graphs


def eos_graph(constant="one"):
    return graph(
        node("c0", "Cast", ["input_ids"], ["ids"]),
        node("eq", "Equal", ["ids", constant], ["is_eos"]),
        node("c1", "Cast", ["is_eos"], ["eos_int"]),
        node("node_argmax", "ArgMax", ["eos_int"], ["pos"]),
        initializers=("one", "other"))


def test_shape_arithmetic_and_eos_search_pass_but_data_compute_does_not():
    g = graph(
        node("shp", "Shape", ["pixels"], ["dims"]),
        node("sl", "Slice", ["dims", "one"], ["part"]),
        node("cat", "Concat", ["part", "one"], ["target"]),
        node("c0", "Cast", ["input_ids"], ["ids"]),
        node("eq", "Equal", ["ids", "one"], ["is_eos"]),
        node("c1", "Cast", ["is_eos"], ["eos_int"]),
        node("node_argmax", "ArgMax", ["eos_int"], ["pos"]),
        node("bad", "Add", ["pixels", "one"], ["data"]),  # reads real tensor data
    )
    cpu = [("Slice", "sl"), ("Concat", "cat"), ("ArgMax", "node_argmax"), ("Add", "bad")]
    result = placement.classify(cpu, g, generated_shape_gathers=0, **EOS)
    assert result["shape_work"] == 2 and result["control_work"] == 1
    assert result["unexplained"] == ["bad"]


def test_generated_gathers_beyond_the_verified_count_are_unexplained():
    cpu = [("Gather", "Gather"), ("Gather", "Gather_token_1"), ("Gather", "Gather_token_3")]
    result = placement.classify(cpu, graph(), generated_shape_gathers=2)
    assert result["ort_generated_shape_gathers"] == 2
    assert result["unexplained"] == ["Gather_token_3"]


def test_an_argmax_over_real_data_is_not_mistaken_for_the_eos_search():
    g = graph(node("logits_max", "ArgMax", ["logits"], ["best"]))
    result = placement.classify([("ArgMax", "logits_max")], g, generated_shape_gathers=0)
    assert result["control_work"] == 0 and result["unexplained"] == ["logits_max"]


def test_an_argmax_counts_as_the_eos_search_only_for_the_eos_constant_in_the_text_encoder():
    cpu = [("ArgMax", "node_argmax")]
    ok = placement.classify(cpu, eos_graph(), 0, **EOS)
    assert ok["control_work"] == 1 and ok["unexplained"] == []
    wrong_value = placement.classify(cpu, eos_graph("other"), 0, **dict(EOS, constants={"other": 7}))
    assert wrong_value["control_work"] == 0 and wrong_value["unexplained"] == ["node_argmax"]
    not_scalar = placement.classify(cpu, eos_graph("other"), 0, **dict(EOS, constants={}))
    assert not_scalar["control_work"] == 0
    image_session = placement.classify(cpu, eos_graph(), 0, **dict(EOS, text_encoder=False))
    assert image_session["control_work"] == 0 and image_session["unexplained"] == ["node_argmax"]
    no_eos_id = placement.classify(cpu, eos_graph(), 0, **dict(EOS, eos_id=None))
    assert no_eos_id["control_work"] == 0


def test_shape_and_size_of_real_data_are_shape_work_not_unexplained():
    g = graph(node("dims", "Shape", ["pixels"], ["d"]), node("count", "Size", ["pixels"], ["n"]))
    result = placement.classify([("Shape", "dims"), ("Size", "count")], g, 0)
    assert result["shape_work"] == 2 and result["unexplained"] == []


def test_a_short_block_does_not_match_the_node_count_ort_declared():
    log = (
        "x VerifyEachNodeIsAssignedToAnEp] Node placements\n"
        "x VerifyEachNodeIsAssignedToAnEp]  Node(s) placed on [CPUExecutionProvider]. Number of nodes: 3\n"
        "x VerifyEachNodeIsAssignedToAnEp]   Slice (a)\n"
        "x VerifyEachNodeIsAssignedToAnEp]   Concat (b)\n")
    (declared,) = placement.declared_counts(log)
    (listed,) = placement.parse_placements(log)
    assert declared == {"CPUExecutionProvider": 3}
    assert placement.count_mismatches(listed, declared) == ["CPUExecutionProvider: declared 3 nodes, listed 2"]
    listed["CPUExecutionProvider"].append(("Add", "c"))
    assert placement.count_mismatches(listed, declared) == []
    assert placement.count_mismatches({}, declared) == ["CPUExecutionProvider: declared 3 nodes, listed 0"]


def test_generated_gathers_count_as_shape_work_only_when_every_generated_gather_is_a_shape_gather():
    assert placement.generated_allowance(14, 14) == 14
    assert placement.generated_allowance(13, 14) == 0  # one reads data and the log cannot say which is on the CPU


def test_the_saved_serving_log_is_read_from_its_compressed_form(tmp_path):
    import gzip

    (tmp_path / "triton.log.gz").write_bytes(gzip.compress(b"hello\n"))
    assert placement.read_log(tmp_path) == "hello\n"


def test_scalar_constants_reads_inline_scalars_and_skips_weights_stored_beside_the_graph():
    onnx = pytest.importorskip("onnx")
    from onnx import TensorProto, helper, numpy_helper
    import numpy as np

    external = numpy_helper.from_array(np.zeros((4, 4), dtype=np.float32), "weight")
    external.data_location = TensorProto.EXTERNAL
    const = helper.make_node("Constant", [], ["two"], value=numpy_helper.from_array(np.array(2, dtype=np.int64)))
    g = helper.make_graph([const], "g", [], [], initializer=[numpy_helper.from_array(np.array([7], dtype=np.int64), "seven"), external])
    assert placement.scalar_constants(g) == {"seven": 7, "two": 2}


def test_a_log_cut_after_a_placement_header_is_refused(tmp_path, capsys):
    (tmp_path / "triton.log").write_text("Node placements\nNode placements\n")
    assert placement.main(tmp_path) == 1
    assert "declares no CUDAExecutionProvider" in capsys.readouterr().err
