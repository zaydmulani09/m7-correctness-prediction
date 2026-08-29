"""M7 post-hoc audit (AST-based, not substring matching -- lesson from
M3/M4's false positives, carried through M5/M6).

Runs at any phase: structural checks always; result-completeness and
permutation-null checks only if those files exist yet.
"""
import ast
import json
import math
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
LOCKED_LOADERS = ["load_mnist_test", "load_fashion_mnist_test", "load_kmnist_test",
                  "load_emnist_letters_test"]
LOCKED_SHIFTS = ["contrast", "occlusion"]


def imported_and_called(path: Path) -> set:
    tree = ast.parse(path.read_text())
    names = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for a in node.names:
                names.add(a.name.split(".")[-1]); names.add(a.asname or a.name)
        elif isinstance(node, ast.ImportFrom):
            for a in node.names:
                names.add(a.name); names.add(a.asname or a.name)
        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name):
                names.add(node.func.id)
            elif isinstance(node.func, ast.Attribute):
                names.add(node.func.attr)
    return names


def code_without_docstrings(path: Path) -> str:
    tree = ast.parse(path.read_text())
    body = path.read_text()
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.FunctionDef, ast.ClassDef, ast.AsyncFunctionDef)):
            doc = ast.get_docstring(node)
            if doc:
                body = body.replace(doc, "")
    return body.lower()


def kw_names(path: Path) -> set:
    tree = ast.parse(path.read_text())
    return {kw.arg for n in ast.walk(tree) if isinstance(n, ast.Call) for kw in n.keywords if kw.arg}


def check_nan_inf(obj, path=""):
    bad = []
    if isinstance(obj, dict):
        for k, v in obj.items():
            bad += check_nan_inf(v, f"{path}/{k}")
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            bad += check_nan_inf(v, f"{path}[{i}]")
    elif isinstance(obj, float) and (math.isnan(obj) or math.isinf(obj)):
        bad.append((path, obj))
    return bad


def main():
    fail, warn = [], []
    cfg = yaml.safe_load(open(ROOT / "configs" / "milestone7.yaml"))

    seen = set(cfg["shifts"]["seen"]); unseen = set(cfg["shifts"]["unseen"])
    if not seen.isdisjoint(unseen):
        fail.append(f"seen/unseen overlap: {seen & unseen}")

    # 1. pool builder + pilot must not touch locked loaders or locked shifts
    for name in ["build_pool.py", "run_pilot.py"]:
        p = ROOT / "scripts" / name
        if not p.exists():
            continue
        used = imported_and_called(p)
        for lf in LOCKED_LOADERS:
            if lf in used:
                fail.append(f"{name} references locked loader {lf}")
        code = code_without_docstrings(p)
        for s in LOCKED_SHIFTS:
            if s in code:
                fail.append(f"{name} references locked shift '{s}' outside docstrings")
        if "unseen" in code and name == "build_pool.py":
            fail.append("build_pool.py subscripts/uses 'unseen'")

    # 2. correctness models: NO class rebalancing (the H_A intervention)
    cm = ROOT / "src" / "confidence" / "correctness_model.py"
    if {"class_weight", "pos_weight"} & kw_names(cm):
        fail.append("correctness_model.py uses class_weight / pos_weight (rebalancing)")

    # 3. response-curve extractor takes no label argument
    rc = ROOT / "src" / "confidence" / "response_curve.py"
    tree = ast.parse(rc.read_text())
    fn = next((n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)
               and n.name == "compute_response_curve_features"), None)
    if fn is None or [a.arg for a in fn.args.args][:3] != ["model", "images", "seed"]:
        fail.append("compute_response_curve_features signature changed / takes a label arg")

    # 4. temperature fitting signature unchanged
    tp = ROOT / "src" / "confidence" / "temperature.py"
    tt = ast.parse(tp.read_text())
    tf = next((n for n in ast.walk(tt) if isinstance(n, ast.FunctionDef) and n.name == "fit_temperature"), None)
    if tf is None or [a.arg for a in tf.args.args][:2] != ["val_logits", "val_labels"]:
        fail.append("fit_temperature signature does not start with (val_logits, val_labels)")

    # 5. build_eval_features.py is the ONLY script allowed to import locked loaders
    bef = ROOT / "scripts" / "build_eval_features.py"
    if bef.exists() and not (set(LOCKED_LOADERS) & imported_and_called(bef)):
        warn.append("build_eval_features.py imports no locked loader (expected to)")

    # 6. permutation-null (if run) must PASS: group-shuffle AUROC ~chance and
    #    no shuffle beats the constant-predictor Brier. (Row-shuffle AUROC is
    #    a scale-invariance artefact -- see the report's integrity section.)
    perm = ROOT / "results" / "metrics" / "permutation_null_test.json"
    if perm.exists():
        pj = json.load(open(perm))
        if "PASS" in pj:
            if not pj["PASS"]:
                fail.append(f"permutation-null did NOT pass: {pj.get('gate')}")
        else:  # legacy schema
            a = pj.get("auroc_vs_real_val_labels", 1.0)
            if a > 0.60:
                fail.append(f"permutation-null AUROC {a:.3f} vs real labels (expected ~0.5)")
    else:
        warn.append("permutation_null_test.json not present yet")

    # 7. pilot / raw results NaN-Inf scan (if present)
    for rp in ["pilot_results.json", "raw_results.json"]:
        f = ROOT / "results" / "metrics" / rp
        if f.exists():
            bad = check_nan_inf(json.load(open(f)))
            if bad:
                warn.append(f"{rp}: {len(bad)} NaN/Inf values (first: {bad[0]})")
        else:
            warn.append(f"{rp} not present yet")

    print("=" * 60); print("MILESTONE 7 AUDIT"); print("=" * 60)
    for w in warn:
        print(f" ~ {w}")
    if fail:
        print(f"AUDIT STATUS: NEEDS FIXES ({len(fail)})")
        for f_ in fail:
            print(f" - {f_}")
        sys.exit(1)
    print("AUDIT STATUS: PASS (structural)")
    print(" - seen/unseen disjoint; pool+pilot free of locked loaders/shifts")
    print(" - correctness models use no class rebalancing")
    print(" - response-curve extractor is label-free by signature")
    print(" - fit_temperature signature intact")
    sys.exit(0)


if __name__ == "__main__":
    main()
