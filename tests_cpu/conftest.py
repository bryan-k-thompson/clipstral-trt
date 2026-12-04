"""Make scripts/ importable and load the Triton Python models by path (stdlib + pytest only)."""

import importlib.util
import sys
from pathlib import Path

DEMO = Path(__file__).resolve().parent.parent
SCRIPTS = DEMO / "scripts"
REPO = DEMO / "triton" / "model_repository"
sys.path.insert(0, str(SCRIPTS))


def load_triton_model(name: str):
    spec = importlib.util.spec_from_file_location(f"{name}_model", REPO / name / "1" / "model.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module
