"""Phase 8 gate -- permutation-null test (M7_DESIGN.md Sec 4.4 / 9.9).

Shuffle the correctness labels WITHIN the pool-train partition only,
retrain m7_core (logreg) + calibrator, evaluate on the real (un-shuffled)
pool-val labels. Expect error-AUROC ~ 0.5 and Brier ~ the base-rate
constant-predictor Brier. If error-AUROC > ~0.55 or Brier beats the
constant predictor -> STOP: investigate leakage before trusting any
locked-benchmark number.

M6's own permutation-null test caught a real row-level split leak; M7
reuses the same base-image group split, so this should pass -- but it is
run to prove it, not assumed.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.confidence.calibration import CALIBRATORS
from src.confidence.correctness_model import MODEL_CTORS
from src.confidence.feature_configs import assemble
from src.confidence.pool_ops import compute_group_ids, grouped_split_indices
from src.evaluation.metrics import brier_score, error_auroc, nll

BLOCK_KEYS = ["msp", "behavior", "ensemble", "geometry", "response", "single_unc"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--calibrator", default=None, help="frozen calibrator name (default: read pilot_results.json)")
    args = ap.parse_args()
    cfg = yaml.safe_load(open(args.config))
    mdir = ROOT / "results" / "metrics"

    cal_name = args.calibrator
    if cal_name is None:
        pj = json.load(open(mdir / "pilot_results.json"))
        cal_name = pj["selected_calibrator"]

    pools = [torch.load(ROOT / "results" / "raw" / f"pool_seed{s}.pt", weights_only=False)
             for s in cfg["seed_list"]]
    blocks = {k: np.concatenate([p[k].numpy() for p in pools], axis=0) for k in BLOCK_KEYS}
    correct = np.concatenate([p["labels_correct"].numpy() for p in pools])
    n = correct.shape[0]
    groups = compute_group_ids(n).numpy()

    tr, val = (i.numpy() for i in grouped_split_indices(torch.as_tensor(groups), 0.2, 0))
    X = assemble(blocks, "m7_core")
    Xtr, Xval = X[tr], X[val]
    ytr_real, yval_real = correct[tr], correct[val]

    rng = np.random.default_rng(0)
    ytr_shuf = ytr_real.copy()
    rng.shuffle(ytr_shuf)

    inner_tr, inner_val = (i.numpy() for i in grouped_split_indices(torch.as_tensor(groups[tr]), 0.2, 1))
    model = MODEL_CTORS["logreg"](seed=0, cfg=cfg["correctness_model"])
    model.fit(Xtr[inner_tr], ytr_shuf[inner_tr], Xtr[inner_val], ytr_shuf[inner_val])
    raw_val = model.predict_proba(Xval)
    cal = CALIBRATORS[cal_name]().fit(model.predict_proba(Xtr[inner_val]), ytr_shuf[inner_val])
    pcp = cal.predict(raw_val)

    base_rate = float(ytr_real.mean())
    const_brier = float(np.mean((base_rate - yval_real) ** 2))
    result = {
        "description": "m7_core logreg trained on SHUFFLED pool-train correctness labels; "
                       "evaluated on REAL pool-val labels. Expect AUROC ~0.5, Brier ~ constant-predictor.",
        "calibrator": cal_name,
        "auroc_vs_real_val_labels": float(error_auroc(pcp, yval_real)),
        "auroc_vs_shuffled_val_sanity": float(error_auroc(pcp, np.random.default_rng(2).permutation(yval_real))),
        "brier_vs_real_val": float(brier_score(pcp, yval_real)),
        "constant_predictor_brier": const_brier,
        "nll_vs_real_val": float(nll(pcp, yval_real)),
        "n_train": int(len(tr)), "n_val": int(len(val)), "base_rate_correct": base_rate,
    }
    a = result["auroc_vs_real_val_labels"]
    result["PASS"] = bool(a < 0.55 and result["brier_vs_real_val"] >= const_brier - 0.01)
    json.dump(result, open(mdir / "permutation_null_test.json", "w"), indent=2)
    print(json.dumps(result, indent=2))
    if not result["PASS"]:
        print("\n*** PERMUTATION-NULL FAILED — STOP AND INVESTIGATE LEAKAGE ***")
        sys.exit(1)
    print("\npermutation-null PASSED (model on shuffled labels ~= chance).")


if __name__ == "__main__":
    main()
