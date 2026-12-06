"""Hash the ONNX graphs, their weight sidecars and the TensorRT plans, so both backends serve the same graph.

`snapshot FILE` runs before the build and saves the ONNX hashes; `record DIGEST --onnx FILE` runs after it, fails if
the ONNX files changed in between (a plan built from old bytes must not be paired with the hashes of new bytes), and
writes engines/provenance.json from the pre-build hashes. `check native` and
`check ort DIR` fail unless the artifacts a Triton server is about to load (or has loaded) hash to the
recorded values; they print the hashes, which the benchmark saves with its results.
Stdlib only, so build_engines.sh can call it with the system python3.
"""

import hashlib
import json
import sys
from pathlib import Path

from common import ENGINE_DIR, ONNX_DIR, ROOT, write_json

REPO = ROOT / "triton" / "model_repository"
RECORD = ENGINE_DIR / "provenance.json"
ENCODERS = ("text", "image")
ONNX_FILES = tuple(f"{enc}.onnx{suffix}" for enc in ENCODERS for suffix in ("", ".data"))
TRT_IMAGE = "nvcr.io/nvidia/tensorrt:26.07-py3"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def onnx_hashes() -> dict:
    return {name: sha256(ONNX_DIR / name) for name in ONNX_FILES}


def snapshot(path: Path) -> dict:
    """Hash the ONNX files now, for `record` to hold the build to."""
    hashes = onnx_hashes()
    write_json(path, hashes)
    return hashes


def record(trt_image_digest: str = "", before: Path | None = None) -> dict:
    """Write the provenance record. With `before`, the ONNX files must still hash to that snapshot."""
    onnx = onnx_hashes()
    if before is not None:
        expected = json.loads(before.read_text())
        changed = sorted(name for name in ONNX_FILES if expected.get(name) != onnx[name])
        if changed:
            sys.exit(f"ERROR: {', '.join(changed)} changed while the engines were building; the plans are not "
                     "provenance-checked against these bytes. Re-run `make engines`.")
        onnx = expected
    data = {"onnx": onnx,
            "plans": {f"{enc}.plan": sha256(ENGINE_DIR / f"{enc}.plan") for enc in ENCODERS},
            "trt_image": TRT_IMAGE, "trt_image_digest": trt_image_digest}
    write_json(RECORD, data)
    return data


def _recorded() -> dict:
    try:
        return json.loads(RECORD.read_text())
    except (OSError, ValueError):
        sys.exit(f"ERROR: {RECORD} is missing or unreadable: the native plans have no graph provenance; "
                 "run `make engines` to rebuild them.")


def check_native(repo: Path = REPO) -> dict:
    """The plans in the repository and the ONNX files in models/onnx match what the build recorded."""
    expected = _recorded()
    actual = {"onnx": {name: sha256(ONNX_DIR / name) for name in ONNX_FILES},
              "plans": {f"{enc}.plan": sha256(repo / f"{enc}_trt" / "1" / "model.plan") for enc in ENCODERS}}
    _compare(expected, actual, ("onnx", "plans"))
    return actual


def check_ort(staged: Path) -> dict:
    """The staged ORT repository holds exactly the ONNX graphs and sidecars the plans were built from."""
    expected = _recorded()
    actual = {"onnx": {f"{enc}.onnx{suffix}": sha256(staged / f"{enc}_ort" / "1" / f"{enc}.onnx{suffix}")
                       for enc in ENCODERS for suffix in ("", ".data")}}
    _compare(expected, actual, ("onnx",))
    return actual


def _compare(expected: dict, actual: dict, sections: tuple) -> None:
    for section in sections:
        for name, digest in actual[section].items():
            if expected[section].get(name) != digest:
                sys.exit(f"ERROR: {section} {name} does not match the recorded build (provenance mismatch): "
                         f"{digest} != {expected[section].get(name)}")


def main(argv: list[str]) -> int:
    if argv[:1] == ["snapshot"] and len(argv) == 2:
        snapshot(Path(argv[1]))
    elif argv[:1] == ["record"] and len(argv) in (1, 2, 4) and (len(argv) < 4 or argv[2] == "--onnx"):
        record(argv[1] if len(argv) >= 2 else "", Path(argv[3]) if len(argv) == 4 else None)
    elif argv == ["check", "native"]:
        print(json.dumps(check_native(), indent=2))
    elif argv[:2] == ["check", "ort"] and len(argv) == 3:
        print(json.dumps(check_ort(Path(argv[2])), indent=2))
    else:
        sys.exit("usage: provenance.py snapshot FILE | record [TRT_IMAGE_DIGEST [--onnx FILE]] | check native | check ort STAGED_DIR")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
