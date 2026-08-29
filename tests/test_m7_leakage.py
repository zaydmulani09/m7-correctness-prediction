"""Structural leakage guards for M7 (mirrors M6's AST-based audit).

The correctness-model pool and the pilot must never touch locked data
(MNIST test, contrast, occlusion, Fashion-MNIST, KMNIST, EMNIST). Only a
future run_benchmark.py is allowed to import the locked loaders.
"""
import ast
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
LOCKED_LOADERS = {
    "load_mnist_test", "load_fashion_mnist_test", "load_kmnist_test",
    "load_emnist_letters_test",
}
LOCKED_SHIFTS = {"contrast", "occlusion"}


def _imports_and_calls(path):
    tree = ast.parse(path.read_text())
    names = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for a in node.names:
                names.add(a.name.split(".")[-1])
        elif isinstance(node, ast.ImportFrom):
            for a in node.names:
                names.add(a.name)
        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name):
                names.add(node.func.id)
            elif isinstance(node.func, ast.Attribute):
                names.add(node.func.attr)
    return names


def _code_without_docstrings(path):
    tree = ast.parse(path.read_text())
    body = path.read_text()
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.FunctionDef, ast.ClassDef)):
            doc = ast.get_docstring(node)
            if doc:
                body = body.replace(doc, "")
    return body.lower()


POOL_AND_PILOT = [
    ROOT / "scripts" / "build_pool.py",
    ROOT / "scripts" / "run_pilot.py",
]


@pytest.mark.parametrize("path", POOL_AND_PILOT, ids=lambda p: p.name)
def test_no_locked_loader_in_pool_or_pilot(path):
    used = _imports_and_calls(path)
    leaked = used & LOCKED_LOADERS
    assert not leaked, f"{path.name} references locked loader(s): {leaked}"


@pytest.mark.parametrize("path", POOL_AND_PILOT, ids=lambda p: p.name)
def test_no_locked_shift_names_in_code(path):
    code = _code_without_docstrings(path)
    for name in LOCKED_SHIFTS:
        assert name not in code, f"{path.name} references locked shift '{name}' outside docstrings"


def test_pool_builder_only_uses_seen_families():
    code = _code_without_docstrings(ROOT / "scripts" / "build_pool.py")
    assert "shifts" in code and "seen" in code
    assert "unseen" not in code


def test_response_curve_extractor_takes_no_labels():
    tree = ast.parse((ROOT / "src" / "confidence" / "response_curve.py").read_text())
    fn = next(n for n in ast.walk(tree)
             if isinstance(n, ast.FunctionDef) and n.name == "compute_response_curve_features")
    args = [a.arg for a in fn.args.args]
    assert "labels" not in args and "y" not in args and "targets" not in args


def test_correctness_model_never_sees_true_label_as_feature():
    """The pilot's target is meta['correct']; assert 'y_true' is only used
    to fit temperature (a training-time calibrator), never as a feature."""
    src = (ROOT / "scripts" / "run_pilot.py").read_text()
    # y_true appears only inside temp_msp calls / its definition
    for line in src.splitlines():
        if "y_true" in line:
            assert ("temp_msp" in line or "meta[\"y_true\"]" in line
                    or "y_true\"]" in line or "labels_true" in line), line
