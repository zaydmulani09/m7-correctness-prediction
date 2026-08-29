"""Phase 8 gate -- permutation-null test (M7_DESIGN.md Sec 4.4 / 9.9).

Retrain m7_core on SHUFFLED pool-train correctness labels, evaluate on the
real (un-shuffled) pool-val labels. A model that genuinely exploits a
train/val leak will score well on real val despite shuffled train labels
AND beat the base-rate constant predictor on a proper scoring rule.

Two shuffles are run (see the M7 report's integrity section for why):

  * ROW shuffle  -- permute labels over all pool-train rows. NOTE: error-
    AUROC is scale-invariant, so if ONE feature is monotonically tied to
    correctness (MSP is), an infinitesimal weight of the right sign --
    which the ~1/sqrt(N) residual finite-sample correlation supplies --
    makes the shuffled-label model inherit that feature's full rank
    order. With msp-only this yields AUROC ~= raw-MSP AUROC even though
    the model has zero calibrated predictive power. So ROW-shuffle AUROC
    is reported descriptively, not gated.

  * GROUP shuffle -- reassign a permuted per-base-image correctness rate
    across groups, then Bernoulli-redraw each row. This destroys the
    residual per-row correlation structure too; a clean (leak-free)
    model collapses to AUROC ~0.5 here. THIS is the gated AUROC check.

PASS iff: GROUP-shuffle error-AUROC < 0.55  AND  neither shuffle's Brier
beats the base-rate constant predictor (i.e. no real predictive power
survived the shuffle).
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import yaml
from sklearn.linear_model import LogisticRegression

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.confidence.feature_configs import assemble
from src.confidence.pool_ops import compute_group_ids, grouped_split_indices
from src.evaluation.metrics import brier_score, error_auroc, nll

BLOCK_KEYS = ["msp", "behavior", "ensemble", "geometry", "response", "single_unc"]


def _fit_eval(Xtr, ytr, Xval, yval):
    mu = Xtr.mean(0, keepdims=True)
    sd = Xtr.std(0, keepdims=True).clip(1e-6)
    m = LogisticRegression(C=0.1, max_iter=2000).fit((Xtr - mu) / sd, ytr)
    p = m.predict_proba((Xval - mu) / sd)[:, 1]
    return {"auroc": float(error_auroc(p, yval)), "brier": float(brier_score(p, yval)),
            "nll": float(nll(p, yval)), "pred_std": float(p.std())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    args = ap.parse_args()
    cfg = yaml.safe_load(open(args.config))
    mdir = ROOT / "results" / "metrics"

    pools = [torch.load(ROOT / "results" / "raw" / f"pool_seed{s}.pt", weights_only=False)
             for s in cfg["seed_list"]]
    blocks = {k: np.concatenate([p[k].numpy() for p in pools], axis=0) for k in BLOCK_KEYS}
    correct = np.concatenate([p["labels_correct"].numpy() for p in pools])
    n = correct.shape[0]
    groups = compute_group_ids(n).numpy()

    tr, val = (i.numpy() for i in grouped_split_indices(torch.as_tensor(groups), 0.2, 0))
    assert len(set(groups[tr]) & set(groups[val])) == 0, "group overlap between train and val"
    yval = correct[val]
    base_rate = float(correct[tr].mean())
    const_brier = float(np.mean((base_rate - yval) ** 2))

    Xc = assemble(blocks, "m7_core")
    Xmsp = assemble(blocks, "msp")
    Xtr_c, Xval_c = Xc[tr], Xc[val]
    Xtr_m, Xval_m = Xmsp[tr], Xmsp[val]

    # ---- ROW shuffle ----
    rng = np.random.default_rng(0)
    y_row = correct[tr].copy()
    rng.shuffle(y_row)
    row_c = _fit_eval(Xtr_c, y_row, Xval_c, yval)
    row_msp = _fit_eval(Xtr_m, y_row, Xval_m, yval)

    # ---- GROUP shuffle ----
    gtr = groups[tr]
    ug = np.unique(gtr)
    rng2 = np.random.default_rng(1)
    g_rate = np.array([correct[tr][gtr == g].mean() for g in ug])
    g_rate_perm = rng2.permutation(g_rate)
    gmap = {g: r for g, r in zip(ug, g_rate_perm)}
    y_grp = (rng2.random(len(gtr)) < np.array([gmap[g] for g in gtr])).astype(float)
    grp_c = _fit_eval(Xtr_c, y_grp, Xval_c, yval)

    # ---- sanity: predict on a fully random val label vector ----
    sane = float(error_auroc(
        LogisticRegression(C=0.1, max_iter=2000)
        .fit((Xtr_c - Xtr_c.mean(0)) / Xtr_c.std(0).clip(1e-6), y_row)
        .predict_proba((Xval_c - Xtr_c.mean(0)) / Xtr_c.std(0).clip(1e-6))[:, 1],
        np.random.default_rng(2).permutation(yval)))

    result = {
        "description": "m7_core logreg trained on SHUFFLED pool-train correctness labels; "
                       "evaluated on REAL pool-val labels.",
        "base_rate_correct": base_rate,
        "constant_predictor_brier": const_brier,
        "group_overlap_train_val": 0,
        "row_shuffle": {
            "m7_core": row_c, "msp_only_reference": row_msp,
            "note": "AUROC here is a scale-invariance artefact -- msp_only_reference "
                    "shows a single monotonic feature alone already yields ~raw-MSP AUROC "
                    "under a shuffle. Not gated; Brier is the honest check.",
        },
        "group_shuffle": {
            "m7_core": grp_c,
            "note": "residual per-row correlation destroyed; this AUROC IS gated.",
        },
        "sanity_auroc_vs_random_val": sane,
    }
    brier_ok = (row_c["brier"] >= const_brier - 0.01) and (grp_c["brier"] >= const_brier - 0.01)
    auroc_ok = grp_c["auroc"] < 0.55
    result["PASS"] = bool(brier_ok and auroc_ok)
    result["gate"] = {
        "group_shuffle_auroc_below_0.55": bool(auroc_ok),
        "no_shuffle_brier_beats_constant": bool(brier_ok),
    }

    json.dump(result, open(mdir / "permutation_null_test.json", "w"), indent=2)
    print(json.dumps(result, indent=2))
    if not result["PASS"]:
        print("\n*** PERMUTATION-NULL FAILED -- STOP AND INVESTIGATE LEAKAGE ***")
        sys.exit(1)
    print("\npermutation-null PASSED: group-shuffle model collapses to chance AUROC "
          f"({grp_c['auroc']:.3f}) and no shuffle beats the constant-predictor Brier.")


if __name__ == "__main__":
    main()
