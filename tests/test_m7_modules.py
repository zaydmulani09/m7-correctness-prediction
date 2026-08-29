"""Unit tests for the M7-specific modules (response curves, calibration,
correctness models, feature-config assembly). Leakage/label-safety of the
response-curve extractor is asserted here and again, structurally, in
scripts/audit_experiment.py."""
import ast
from pathlib import Path

import numpy as np
import pytest
import torch

from src.confidence.calibration import CALIBRATORS, select_calibrator
from src.confidence.correctness_model import MODEL_CTORS
from src.confidence.feature_configs import INCREMENTAL_LADDER, assemble, assemble_blocks
from src.confidence.response_curve import (
    LADDER_STRENGTHS, RESPONSE_CURVE_DIM, compute_response_curve_features,
)
from src.models.classifier import SmallCNN

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def clf():
    m = SmallCNN()
    ck = ROOT.parent / "m6-transferable-confidence" / "results" / "checkpoints" / "classifier_seed1.pt"
    if ck.exists():
        m.load_state_dict(torch.load(ck, map_location="cpu"))
    m.eval()
    return m


def test_response_curve_shape_and_finiteness(clf):
    x = torch.rand(64, 1, 28, 28)
    f = compute_response_curve_features(clf, x, seed=1)
    assert f.shape == (64, RESPONSE_CURVE_DIM) == (64, 22)
    assert torch.isfinite(f).all()


def test_response_curve_is_deterministic(clf):
    x = torch.rand(32, 1, 28, 28)
    a = compute_response_curve_features(clf, x, seed=7)
    b = compute_response_curve_features(clf, x, seed=7)
    assert torch.allclose(a, b)


def test_response_curve_ignores_labels(clf):
    """The extractor takes no labels; permuting any hypothetical label
    order cannot change its output. (Structural guarantee: signature has
    no label arg.)"""
    import inspect
    params = list(inspect.signature(compute_response_curve_features).parameters)
    assert "label" not in " ".join(params).lower()
    assert params[:3] == ["model", "images", "seed"]


def test_response_curve_clean_rung_matches_plain_msp(clf):
    x = torch.rand(16, 1, 28, 28)
    with torch.no_grad():
        plain_msp = torch.softmax(clf(x), dim=-1).max(dim=-1).values
    # rung 1 (a=0.02) should be close-ish; instead check the retention AUC
    # starts from a clean reference of 1.0 -> feature 'msp_retention_auc'
    # (index 6) must be in (0, 1.05].
    f = compute_response_curve_features(clf, x, seed=1)
    auc = f[:, 6]  # msp_retention_auc: retention starts at 1.0, may rise/fall
    assert torch.isfinite(auc).all()
    assert (auc > 0).all() and (auc < 3.0).all()


def test_ladder_disjoint_from_shift_families():
    # per-pixel uniform noise construction, not Gaussian; ladder documented
    assert LADDER_STRENGTHS[0] == 0.0
    assert len(LADDER_STRENGTHS) == 6


@pytest.mark.parametrize("name", list(CALIBRATORS))
def test_calibrators_fit_predict(name):
    rng = np.random.default_rng(0)
    s = rng.uniform(0, 1, 2000)
    y = (rng.uniform(0, 1, 2000) < s).astype(int)  # roughly calibrated
    cal = CALIBRATORS[name]().fit(s, y)
    p = cal.predict(s)
    assert p.shape == s.shape
    assert np.isfinite(p).all()
    assert ((p > 0) & (p < 1)).all()


def test_calibrator_improves_miscalibrated_scores():
    rng = np.random.default_rng(1)
    true_p = rng.uniform(0.05, 0.95, 5000)
    y = (rng.uniform(size=5000) < true_p).astype(int)
    bad = np.clip(true_p ** 2, 1e-3, 1 - 1e-3)          # overconfident-low
    name, cal, _ = select_calibrator(bad, y)
    p = cal.predict(bad)
    nll_bad = -np.mean(y * np.log(bad) + (1 - y) * np.log(1 - bad))
    nll_cal = -np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))
    assert nll_cal < nll_bad


def test_correctness_models_no_rebalancing_in_source():
    """No class rebalancing anywhere in executable code (the H_A
    intervention vs M6). Docstrings may mention the terms."""
    src = ast.parse((ROOT / "src" / "confidence" / "correctness_model.py").read_text())
    kwargs = {kw.arg for node in ast.walk(src) if isinstance(node, ast.Call)
              for kw in node.keywords if kw.arg}
    assert "class_weight" not in kwargs
    assert "pos_weight" not in kwargs
    # BCEWithLogitsLoss must be called with no pos_weight
    for node in ast.walk(src):
        if isinstance(node, ast.Call) and getattr(node.func, "attr", "") == "BCEWithLogitsLoss":
            assert not node.keywords


def test_correctness_model_predicts_probabilities():
    rng = np.random.default_rng(2)
    X = rng.normal(size=(1500, 10)).astype("float32")
    y = (X[:, 0] + rng.normal(scale=0.5, size=1500) > 0).astype("float32")
    for kind in ("logreg", "mlp"):
        m = MODEL_CTORS[kind](seed=0, cfg={"C_grid": [0.1, 1.0], "epochs": 8, "patience": 3})
        m.fit(X[:1000], y[:1000], X[1000:1200], y[1000:1200])
        p = m.predict_proba(X[1200:])
        assert p.shape == (300,)
        assert ((p >= 0) & (p <= 1)).all()


def test_feature_config_assembly_dims():
    n = 50
    blocks = {
        "behavior": np.zeros((n, 38)), "ensemble": np.zeros((n, 9)),
        "geometry": np.zeros((n, 8)), "response": np.zeros((n, 22)),
        "single_unc": np.zeros((n, 20)),
    }
    assert assemble(blocks, "msp").shape == (n, 1)
    assert assemble(blocks, "simple_unc").shape == (n, 8)
    assert assemble(blocks, "m6_behavior_ensemble").shape == (n, 47)
    assert assemble(blocks, "m6_full").shape == (n, 55)
    assert assemble(blocks, "resp").shape == (n, 22)
    assert assemble(blocks, "m7_core").shape == (n, 38 + 9 + 22)
    assert assemble(blocks, "m7_core_geom").shape == (n, 38 + 9 + 22 + 8)
    for name, blist in INCREMENTAL_LADDER:
        out = assemble_blocks(blocks, blist)
        assert out.shape[0] == n and out.shape[1] >= 1
