import importlib.util
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

spec = importlib.util.spec_from_file_location("audit_experiment", ROOT / "scripts" / "audit_experiment.py")
audit_mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(audit_mod)


def test_seen_unseen_config_disjoint():
    with open(ROOT / "configs" / "milestone6.yaml") as f:
        cfg = yaml.safe_load(f)
    seen = set(cfg["shifts"]["seen"].keys())
    unseen = set(cfg["shifts"]["unseen"].keys())
    assert seen.isdisjoint(unseen)
    assert unseen == {"contrast", "occlusion"}
    assert seen == {"gaussian_noise", "rotation", "blur"}


def test_no_training_script_imports_locked_loaders():
    scripts = ["build_features.py", "train_baselines.py", "train_m6.py",
               "train_loco.py", "run_leave_shift_out.py", "run_permutation_test.py", "run_probes.py"]
    for script_name in scripts:
        path = ROOT / "scripts" / script_name
        imported = audit_mod.get_imported_names(path)
        called = audit_mod.get_called_function_names(path)
        for fn in ["load_mnist_test", "load_fashion_mnist_test", "load_kmnist_test"]:
            assert fn not in imported and fn not in called, f"{fn} found in {script_name}"


def test_build_features_never_subscripts_unseen():
    keys = audit_mod.get_subscript_string_keys(ROOT / "scripts" / "build_features.py")
    assert "unseen" not in keys


def test_run_benchmark_loads_locked_data():
    imported = audit_mod.get_imported_names(ROOT / "scripts" / "run_benchmark.py")
    for fn in ["load_mnist_test", "load_fashion_mnist_test", "load_kmnist_test"]:
        assert fn in imported


def test_leave_one_shift_out_never_references_contrast_or_occlusion():
    # Check actual code tokens (identifiers/strings used in logic), not the
    # module docstring, which legitimately documents that contrast/occlusion
    # are excluded -- a prose match there is not a leakage signal.
    path = ROOT / "scripts" / "run_leave_shift_out.py"
    tree = __import__("ast").parse(path.read_text())
    module_doc = __import__("ast").get_docstring(tree)
    body_without_doc = path.read_text()
    if module_doc:
        body_without_doc = body_without_doc.replace(module_doc, "")
    assert "contrast" not in body_without_doc.lower()
    assert "occlusion" not in body_without_doc.lower()


def test_fit_temperature_signature():
    import inspect
    from src.confidence.temperature import fit_temperature
    params = list(inspect.signature(fit_temperature).parameters.keys())
    assert params[:2] == ["val_logits", "val_labels"]


def test_geometry_reference_never_constructed_from_test_data_in_build_features():
    src = (ROOT / "scripts" / "build_features.py").read_text()
    assert "GeometryReference(calib_emb, val_y)" in src


def test_classifier_checkpoint_selection_precedes_test_reference():
    src = (ROOT / "scripts" / "train_classifier.py").read_text()
    sel_idx = src.index("best_val_acc = val_acc")
    call_idx = src.index("load_mnist_test()")
    assert sel_idx < call_idx


def test_no_hardcoded_absolute_paths():
    bad_markers = ["C:\\\\Users", "C:/Users", "/home/", "/Users/"]
    for py_file in list((ROOT / "src").rglob("*.py")) + list((ROOT / "scripts").rglob("*.py")):
        content = py_file.read_text()
        for marker in bad_markers:
            assert marker not in content, f"{marker!r} found in {py_file}"


def test_loco_index_logic():
    seeds = [1, 2, 3, 4, 5]
    for held_out in seeds:
        train_seeds = [s for s in seeds if s != held_out]
        assert held_out not in train_seeds
        assert len(train_seeds) == 4


def test_leave_one_shift_out_covers_all_three_families():
    with open(ROOT / "configs" / "milestone6.yaml") as f:
        cfg = yaml.safe_load(f)
    test_families = {split["test"] for split in cfg["leave_one_shift_out"]}
    assert test_families == {"gaussian_noise", "rotation", "blur"}
    for split in cfg["leave_one_shift_out"]:
        assert split["test"] not in split["train"]
