"""Classify every CPU-placed node in the ORT serving sessions of a spike run.

Reads the verbose Triton log (two "Node placements" blocks, one per encoder session) and the
source ONNX graphs. Each block's listed nodes must equal the node count ORT declares for it. A CPU
node passes if it is a Shape/Size op, or every input is derived only from constants, initializers
and Shape/Size ops (shape work), or it is the text encoder's EOS-position ArgMax: an ArgMax over
Cast(Equal(Cast(input_ids), c)) where c is the scalar EOS token id from the model config (control
work). ORT-generated `Gather_token_*` nodes are absent from the source graph, so they are checked in
the ORT-optimized graph: every generated Gather there must be a Gather of a Shape output by a
constant, and the CPU session must list no more of them than the optimized graph holds.
Needs onnx and onnxruntime beyond the pinned environment:

    uv run --frozen --with onnx --with onnxruntime python3 scripts/placement.py RUN_DIR

RUN_DIR holds triton.log (or triton.log.gz) and evidence.json; it runs offline, without a GPU.
"""

import gzip
import json
import re
import sys
import tempfile
from collections import Counter
from pathlib import Path

from common import ROOT, write_json

BLOCK = re.compile(r"Node\(s\) placed on \[(\w+)\]\. Number of nodes: (\d+)")
NODE = re.compile(r"VerifyEachNodeIsAssignedToAnEp\]   (\w+) \((.*?)\)\s*(?:\x1b\[m)?$")
SHAPE_OPS = {"Shape", "Size"}
GENERATED = re.compile(r"Gather(_token_\d+)?")


def parse_placements(text: str) -> list[dict[str, list[tuple[str, str]]]]:
    """One {provider: [(op_type, node_name)]} per "Node placements" block, in log order."""
    sessions, current = [], None
    for line in text.splitlines():
        if "Node placements" in line:
            sessions.append({})
        elif sessions and (match := BLOCK.search(line)):
            current = sessions[-1].setdefault(match.group(1), [])
        elif current is not None and (match := NODE.search(line.rstrip())):
            current.append((match.group(1), match.group(2)))
    return sessions


def declared_counts(text: str) -> list[dict[str, int]]:
    """One {provider: node count ORT declared} per "Node placements" block, in log order."""
    sessions = []
    for line in text.splitlines():
        if "Node placements" in line:
            sessions.append({})
        elif sessions and (match := BLOCK.search(line)):
            sessions[-1][match.group(1)] = int(match.group(2))
    return sessions


def count_mismatches(placement: dict, declared: dict) -> list[str]:
    """Providers whose listed nodes differ in number from the count ORT declared (a short or cut block)."""
    return [f"{provider}: declared {declared.get(provider)} nodes, listed {len(placement.get(provider, []))}"
            for provider in sorted(set(placement) | set(declared))
            if len(placement.get(provider, [])) != declared.get(provider)]


def classify(cpu: list[tuple[str, str]], graph, generated_shape_gathers: int, eos_id=None, constants=None,
             text_encoder: bool = False) -> dict:
    """Split CPU nodes into shape/control work and anything unexplained.

    The EOS search is control work only in the text encoder (`text_encoder`) and only when the Equal's second
    operand is a scalar constant (`constants`: tensor name -> value) equal to `eos_id`.
    """
    producers = {out: node for node in graph.node for out in node.output}
    initializers = {init.name for init in graph.initializer}
    by_name = {node.name: node for node in graph.node}
    memo: dict[str, bool] = {}

    def shape_only(tensor: str) -> bool:
        if tensor in memo:
            return memo[tensor]
        if tensor == "" or tensor in initializers:
            return True
        node = producers.get(tensor)
        if node is None:
            return False  # a graph input carrying data
        # A Shape/Size output depends only on tensor shapes; Constant-like ops have no inputs.
        memo[tensor] = node.op_type in SHAPE_OPS or all(shape_only(i) for i in node.input)
        return memo[tensor]

    shape_work, control_work, generated, unexplained = [], [], [], []
    # ORT numbers its generated nodes per session, so the CUDA session's names can differ by one from the
    # CPU-optimized graph used below: match by pattern and compare counts, not names.
    for op, name in cpu:
        node = by_name.get(name)
        if node is None:
            (generated if GENERATED.fullmatch(name) and op == "Gather" else unexplained).append(name)
        elif op == "ArgMax" and text_encoder and _is_eos_search(node, producers, eos_id, constants or {}):
            control_work.append(name)
        elif node.op_type in SHAPE_OPS or all(shape_only(i) for i in node.input):  # Shape/Size of data is shape work
            shape_work.append(name)
        else:
            unexplained.append(name)
    if len(generated) > generated_shape_gathers:
        unexplained += generated[generated_shape_gathers:]
        generated = generated[:generated_shape_gathers]
    return {"shape_work": len(shape_work), "control_work": len(control_work),
            "ort_generated_shape_gathers": len(generated), "unexplained": unexplained}


def _is_eos_search(node, producers, eos_id, constants) -> bool:
    """ArgMax over Cast(Equal(Cast(input_ids), EOS)): the position of the EOS token, EOS being `eos_id`."""
    cast = producers.get(node.input[0])
    equal = producers.get(cast.input[0]) if cast is not None and cast.op_type == "Cast" else None
    if equal is None or equal.op_type != "Equal" or len(equal.input) != 2 or eos_id is None:
        return False
    source = producers.get(equal.input[0])
    return (source is not None and source.op_type == "Cast" and source.input[0] == "input_ids"
            and equal.input[1] in constants and constants[equal.input[1]] == eos_id)


def scalar_constants(graph) -> dict:
    """{tensor name: value} for every scalar initializer and Constant node in the graph."""
    from onnx import TensorProto, numpy_helper

    out = {}
    for init in graph.initializer:
        if init.data_location == TensorProto.EXTERNAL:  # weights live beside the graph; a scalar is stored inline
            continue
        array = numpy_helper.to_array(init)
        if array.size == 1:
            out[init.name] = array.reshape(()).item()
    for node in graph.node:
        if node.op_type == "Constant" and len(node.output) == 1:
            for attr in node.attribute:
                if attr.name == "value" and attr.HasField("t"):
                    array = numpy_helper.to_array(attr.t)
                    if array.size == 1:
                        out[node.output[0]] = array.reshape(()).item()
    return out


def optimized_shape_gathers(model: Path, scratch: Path) -> tuple[int, int]:
    """(ORT-generated Gathers of a constant index from a Shape output, all ORT-generated Gathers) in the
    optimized graph. The two differ when a generated Gather reads data, which a CPU `Gather_token_*` could be."""
    import onnx
    import onnxruntime as ort

    options = ort.SessionOptions()
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    out = scratch / f"{model.stem}_opt.onnx"
    options.optimized_model_filepath = str(out)
    options.add_session_config_entry("session.optimized_model_external_initializers_file_name", f"{model.stem}_opt.data")
    options.add_session_config_entry("session.optimized_model_external_initializers_min_size_in_bytes", "1024")
    ort.InferenceSession(str(model), options, providers=["CPUExecutionProvider"])
    graph = onnx.load(str(out), load_external_data=False).graph
    producers = {o: n for n in graph.node for o in n.output}
    initializers = {i.name for i in graph.initializer}
    generated = [n for n in graph.node if n.op_type == "Gather" and GENERATED.fullmatch(n.name)]
    shape_gathers = sum(n.input[1] in initializers and producers.get(n.input[0]) is not None
                        and producers[n.input[0]].op_type == "Shape" for n in generated)
    return shape_gathers, len(generated)


def generated_allowance(shape_gathers: int, all_generated: int) -> int:
    """CPU `Gather_token_*` nodes that may count as shape work: all of them when every generated Gather in the
    optimized graph is a shape Gather, none when one reads data (the log cannot say which one is on the CPU)."""
    return shape_gathers if shape_gathers == all_generated else 0


def read_log(run: Path) -> str:
    """The saved serving log: triton.log, or triton.log.gz when it was compressed for the repository."""
    plain, packed = run / "triton.log", run / "triton.log.gz"
    if plain.exists():
        return plain.read_text(errors="replace")
    with gzip.open(packed, "rt", errors="replace") as f:
        return f.read()


def eos_token_id() -> int:
    config = json.loads((ROOT / "models/Mistral-Multimodal-Embed-1B/config.json").read_text())
    return int(config["eos_token_id"])


def main(run: Path) -> int:
    log_text = read_log(run)
    sessions, declared = parse_placements(log_text), declared_counts(log_text)
    if len(sessions) != 2 or len(declared) != 2:
        print(f"ERROR: expected 2 placement blocks, found {len(sessions)}", file=sys.stderr)
        return 1
    if not all("CUDAExecutionProvider" in block for block in declared):  # a log cut after a header declares nothing
        print("ERROR: a placement block declares no CUDAExecutionProvider nodes (truncated log?)", file=sys.stderr)
        return 1
    import onnx

    report, failed = {}, False
    with tempfile.TemporaryDirectory() as scratch:
        for index, placement in enumerate(sessions):
            cpu, cuda = placement.get("CPUExecutionProvider", []), placement.get("CUDAExecutionProvider", [])
            # The vision session is the one with a Conv; the text session is the one with an ArgMax on CPU.
            name = "image" if any(op == "Conv" for op, _ in cuda) else "text"
            model = ROOT / f"models/onnx/{name}.onnx"
            graph = onnx.load(str(model), load_external_data=False).graph
            shape_gathers, all_generated = optimized_shape_gathers(model, Path(scratch))
            result = classify(cpu, graph, generated_allowance(shape_gathers, all_generated), eos_id=eos_token_id(), constants=scalar_constants(graph),
                              text_encoder=name == "text")
            if mismatch := count_mismatches(placement, declared[index]):  # recorded only when something is short
                result["count_mismatch"] = mismatch
            result.update(cpu_nodes=len(cpu), cuda_nodes=len(cuda), cpu_ops=dict(Counter(op for op, _ in cpu)),
                          cuda_heavy_ops={op: n for op, n in Counter(op for op, _ in cuda).items()
                                          if op in {"MatMul", "FusedMatMul", "Gemm", "Conv", "Softmax"}})
            report[name] = result
            failed |= bool(result["unexplained"] or result.get("count_mismatch"))
    failed |= set(report) != {"image", "text"}
    write_json(run / "placement.json", report)
    evidence = json.loads((run / "evidence.json").read_text())
    evidence["placement"] = "failed" if failed else "passed"
    write_json(run / "evidence.json", evidence)
    print(f"placement: {'FAILED' if failed else 'all CPU nodes are shape or control work'} -> {run / 'placement.json'}")
    return 1 if failed else 0


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit("usage: placement.py RUN_DIR")
    sys.exit(main(Path(sys.argv[1])))
