"""Phase 6 -- cheap falsification pilot (M7_DESIGN.md Sec 3.3).

Touches NO locked data. Uses only the seen-condition pools
(clean + gaussian_noise/rotation/blur), group-aware splits throughout.

Pilot A : calibration on seen data (pool-train -> pool-val). Fixes the
          calibrator choice (by pool-val NLL) that the rest of M7 uses.
Pilot B : pseudo-unseen transfer via leave-one-shift-family-out (3 folds
          x 5 classifier seeds = 15 cells). THE GATE.
Pilot C : incremental value -- nested logistic models, does the new M7
          information beat MSP / Platt-MSP / simple_unc? (runs inside B)

Gate (jointly falsifies H_A and H_B, cheaply) if BOTH:
  (i)  m7_core (calibrated) does NOT improve Brier AND NLL over Platt-MSP
       on the held-out family, across-cell 95% CI excluding 0; AND
  (ii) no feature superset beats MSP on NLL OR error-AUROC, CI excluding 0.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import yaml
from sklearn.linear_model import LogisticRegression

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.confidence.calibration import CALIBRATORS, select_calibrator
from src.confidence.correctness_model import MODEL_CTORS
from src.confidence.feature_configs import INCREMENTAL_LADDER, assemble, assemble_blocks
from src.confidence.pool_ops import compute_group_ids, grouped_split_indices
from src.confidence.temperature import fit_temperature
from src.evaluation.metrics import (
    accuracy, adaptive_ece, brier_score, calibration_slope_intercept, error_auprc,
    error_auroc, expected_calibration_error, nll, score_spread,
)
from src.evaluation.selective import aurc, eaurc

FAMILY_ID = {"clean": 0, "gaussian_noise": 1, "rotation": 2, "blur": 3}
BLOCK_KEYS = ["msp", "behavior", "ensemble", "geometry", "response", "single_unc"]


# --------------------------------------------------------------------------- #
def load_pools(cfg):
    pools = [torch.load(ROOT / "results" / "raw" / f"pool_seed{s}.pt", weights_only=False)
             for s in cfg["seed_list"]]
    blocks = {k: np.concatenate([p[k].numpy() for p in pools], axis=0) for k in BLOCK_KEYS}
    meta = {
        "correct": np.concatenate([p["labels_correct"].numpy() for p in pools]),
        "y_true": np.concatenate([p["labels_true"].numpy() for p in pools]),
        "family": np.concatenate([p["shift_family_id"].numpy() for p in pools]),
        "severity": np.concatenate([p["severity"].numpy() for p in pools]),
        "clf": np.concatenate([np.full(p["labels_correct"].shape[0], p["classifier_id"]) for p in pools]),
        "logits": np.concatenate([p["logits"].numpy() for p in pools], axis=0),
    }
    n = meta["correct"].shape[0]
    meta["group"] = compute_group_ids(n).numpy()
    return blocks, meta, n


def sub(blocks, idx):
    return {k: v[idx] for k, v in blocks.items()}


def gsplit(groups_np, frac, seed):
    """grouped_split_indices -> (train_idx, val_idx) as numpy int arrays."""
    a, b = grouped_split_indices(torch.as_tensor(groups_np), frac, seed)
    return a.numpy(), b.numpy()


def all_metrics(pcp, correct):
    pcp = np.clip(np.asarray(pcp, float), 1e-7, 1 - 1e-7)
    correct = np.asarray(correct, float)
    si = calibration_slope_intercept(pcp, correct)
    sp = score_spread(pcp)
    return {
        "acc": accuracy(correct), "brier": brier_score(pcp, correct), "nll": nll(pcp, correct),
        "ece": expected_calibration_error(pcp, correct), "adaece": adaptive_ece(pcp, correct),
        "err_auroc": error_auroc(pcp, correct), "err_auprc": error_auprc(pcp, correct),
        "aurc": aurc(pcp, correct), "eaurc": eaurc(pcp, correct),
        "cal_slope": si["slope"], "cal_intercept": si["intercept"],
        "pcp_std": sp["std"], "pcp_p5_95": sp["p5_p95_range"],
    }


def temp_msp(logits_eval, logits_fit, y_fit):
    T = fit_temperature(torch.tensor(logits_fit, dtype=torch.float32),
                        torch.tensor(y_fit, dtype=torch.long))
    p = F.softmax(torch.tensor(logits_eval, dtype=torch.float32) / T, dim=-1)
    return p.max(dim=-1).values.numpy(), float(T)


def fit_correctness(blocks, meta, tr, ca, ev, config, kind, cfg, init_seed, calibrator_name):
    """Fit predictor on tr, fit calibrator on ca, return calibrated pcp on ev."""
    Xtr, ytr = assemble(sub(blocks, tr), config), meta["correct"][tr]
    Xca, yca = assemble(sub(blocks, ca), config), meta["correct"][ca]
    Xev = assemble(sub(blocks, ev), config)
    # inner group split of tr for C-selection / early stopping
    i_fit, i_val = gsplit(meta["group"][tr], 0.2, init_seed)
    model = MODEL_CTORS[kind](seed=init_seed, cfg=cfg["correctness_model"])
    model.fit(Xtr[i_fit], ytr[i_fit], Xtr[i_val], ytr[i_val])
    raw_ca = model.predict_proba(Xca)
    raw_ev = model.predict_proba(Xev)
    cal = CALIBRATORS[calibrator_name]().fit(raw_ca, yca)
    return cal.predict(raw_ev)


# --------------------------------------------------------------------------- #
def pilot_A(blocks, meta, n, cfg):
    seed = 0
    rest, poolval = gsplit(meta["group"], 0.2, seed)
    tr_i, calib_i = gsplit(meta["group"][rest], 0.2, seed + 1)
    tr, calib = rest[tr_i], rest[calib_i]
    y_pv = meta["correct"][poolval]
    out = {"methods": {}, "calibrator_selection": {}}

    msp_pv = blocks["msp"][poolval, 0]
    out["methods"]["msp_raw"] = all_metrics(msp_pv, y_pv)

    for cname in ("platt", "isotonic", "temperature", "beta"):
        cal = CALIBRATORS[cname]().fit(blocks["msp"][calib, 0], meta["correct"][calib])
        out["methods"][f"msp_{cname}"] = all_metrics(cal.predict(msp_pv), y_pv)

    tmsp, T = temp_msp(meta["logits"][poolval],
                       meta["logits"][tr][meta["family"][tr] == 0],
                       meta["y_true"][tr][meta["family"][tr] == 0])
    out["methods"]["msp_tempscaled_multiclass"] = all_metrics(tmsp, y_pv)
    out["temperature_multiclass"] = T

    # m7_core raw scores -> pick calibrator by pool-val NLL
    Xtr = assemble(sub(blocks, tr), "m7_core")
    i_fit, i_val = gsplit(meta["group"][tr], 0.2, seed)
    lr = MODEL_CTORS["logreg"](seed=seed, cfg=cfg["correctness_model"])
    lr.fit(Xtr[i_fit], meta["correct"][tr][i_fit], Xtr[i_val], meta["correct"][tr][i_val])
    raw_calib = lr.predict_proba(assemble(sub(blocks, calib), "m7_core"))
    raw_pv = lr.predict_proba(assemble(sub(blocks, poolval), "m7_core"))
    for cname in cfg["calibration"]["candidates"]:
        cal = CALIBRATORS[cname]().fit(raw_calib, meta["correct"][calib])
        out["calibrator_selection"][cname] = all_metrics(cal.predict(raw_pv), y_pv)
    best_cal = min(out["calibrator_selection"], key=lambda c: out["calibrator_selection"][c]["nll"])
    out["selected_calibrator"] = best_cal
    out["methods"]["m7_core_logreg_raw"] = all_metrics(raw_pv, y_pv)
    out["methods"][f"m7_core_logreg_{best_cal}"] = out["calibrator_selection"][best_cal]

    for kind in ("logreg", "mlp"):
        pcp = fit_correctness(blocks, meta, tr, calib, poolval, "m7_core", kind, cfg, seed, best_cal)
        out["methods"][f"m7_core_{kind}_cal"] = all_metrics(pcp, y_pv)

    return out, best_cal


# --------------------------------------------------------------------------- #
def boot_cells(values, n_resamples=2000, seed=0):
    v = np.asarray(values, float)
    v = v[np.isfinite(v)]
    if len(v) == 0:
        return {"mean": float("nan"), "lo": float("nan"), "hi": float("nan"), "n": 0, "n_neg": 0, "n_pos": 0}
    rng = np.random.default_rng(seed)
    means = [v[rng.integers(0, len(v), len(v))].mean() for _ in range(n_resamples)]
    return {"mean": float(v.mean()), "lo": float(np.percentile(means, 2.5)),
            "hi": float(np.percentile(means, 97.5)), "n": int(len(v)),
            "n_neg": int((v < 0).sum()), "n_pos": int((v > 0).sum())}


def pilot_BC(blocks, meta, cfg, calibrator_name):
    folds = cfg["leave_one_shift_out"]
    cell_methods = []          # list of dicts: {fold,clf, method-> metrics}
    cell_incr = []             # list of dicts: {fold,clf, laddername-> metrics}

    for fold in folds:
        test_fid = FAMILY_ID[fold["test"]]
        train_fids = {0} | {FAMILY_ID[f] for f in fold["train"]}
        for s in cfg["seed_list"]:
            clf = meta["clf"] == s
            tr_all = np.where(clf & np.isin(meta["family"], list(train_fids)))[0]
            ev = np.where(clf & (meta["family"] == test_fid))[0]
            i_tr, i_ca = gsplit(meta["group"][tr_all], 0.2, 0)
            tr, ca = tr_all[i_tr], tr_all[i_ca]
            y_ev = meta["correct"][ev]

            m = {}
            msp_ev = blocks["msp"][ev, 0]
            m["msp_raw"] = all_metrics(msp_ev, y_ev)
            pc = CALIBRATORS["platt"]().fit(blocks["msp"][ca, 0], meta["correct"][ca])
            m["platt_msp"] = all_metrics(pc.predict(msp_ev), y_ev)
            tm, _ = temp_msp(meta["logits"][ev],
                             meta["logits"][tr][meta["family"][tr] == 0],
                             meta["y_true"][tr][meta["family"][tr] == 0])
            m["temp_msp"] = all_metrics(tm, y_ev)
            for cfgname, kind in [("m7_core", "logreg"), ("m7_core", "mlp"),
                                  ("simple_unc", "logreg"), ("m6_behavior_ensemble", "logreg")]:
                pcp = fit_correctness(blocks, meta, tr, ca, ev, cfgname, kind, cfg, 0, calibrator_name)
                m[f"{cfgname}_{kind}"] = all_metrics(pcp, y_ev)
            cell_methods.append({"fold": fold["test"], "clf": int(s), **m})

            # ----- Pilot C incremental ladder (plain standardized logistic) -----
            inc = {}
            for name, blist in INCREMENTAL_LADDER:
                Xtr = assemble_blocks(sub(blocks, tr), blist)
                Xev = assemble_blocks(sub(blocks, ev), blist)
                mu, sd = Xtr.mean(0, keepdims=True), Xtr.std(0, keepdims=True).clip(1e-6)
                clf_lr = LogisticRegression(max_iter=2000)
                clf_lr.fit((Xtr - mu) / sd, meta["correct"][tr])
                pcp = clf_lr.predict_proba((Xev - mu) / sd)[:, 1]
                inc[name] = all_metrics(pcp, y_ev)
            inc["platt_msp"] = m["platt_msp"]
            cell_incr.append({"fold": fold["test"], "clf": int(s), **inc})

    # ---------------- aggregate across the 15 cells ----------------
    def diffs(a_key, b_key, metric, source):
        rows = cell_methods if source == "m" else cell_incr
        return [c[a_key][metric] - c[b_key][metric] for c in rows]

    agg = {}
    # gate condition (i): m7_core_logreg vs platt_msp  (improvement => negative)
    agg["gate_i_brier_m7core_minus_platt"] = boot_cells(diffs("m7_core_logreg", "platt_msp", "brier", "m"))
    agg["gate_i_nll_m7core_minus_platt"] = boot_cells(diffs("m7_core_logreg", "platt_msp", "nll", "m"))
    agg["gate_i_brier_m7mlp_minus_platt"] = boot_cells(diffs("m7_core_mlp", "platt_msp", "brier", "m"))
    agg["gate_i_nll_m7mlp_minus_platt"] = boot_cells(diffs("m7_core_mlp", "platt_msp", "nll", "m"))
    # ranking guardrail: m7_core_logreg err_auroc vs msp (want >= 0)
    agg["m7core_minus_msp_err_auroc"] = boot_cells(diffs("m7_core_logreg", "msp_raw", "err_auroc", "m"))

    # gate condition (ii): incremental supersets vs MSP and vs simple_unc
    for name, _ in INCREMENTAL_LADDER:
        if name == "msp":
            continue
        agg[f"incr_{name}_minus_msp_nll"] = boot_cells(diffs(name, "msp", "nll", "c"))
        agg[f"incr_{name}_minus_msp_auroc"] = boot_cells(diffs(name, "msp", "err_auroc", "c"))
        agg[f"incr_{name}_minus_platt_nll"] = boot_cells(diffs(name, "platt_msp", "nll", "c"))
    agg["incr_response_minus_simpleunc_nll"] = boot_cells(diffs("+response_curve", "+simple_unc", "nll", "c"))
    agg["incr_response_minus_simpleunc_auroc"] = boot_cells(diffs("+response_curve", "+simple_unc", "err_auroc", "c"))

    # ---------------- gate verdict ----------------
    def improves(d):   # improvement = metric went DOWN, upper CI < 0
        return d["hi"] < 0
    def improves_up(d):  # improvement = metric went UP, lower CI > 0
        return d["lo"] > 0

    cond_i = improves(agg["gate_i_brier_m7core_minus_platt"]) and improves(agg["gate_i_nll_m7core_minus_platt"])
    cond_ii = any(
        improves(agg[f"incr_{name}_minus_msp_nll"]) or improves_up(agg[f"incr_{name}_minus_msp_auroc"])
        for name, _ in INCREMENTAL_LADDER if name != "msp"
    )
    verdict = {
        "cond_i_m7core_beats_platt_on_brier_and_nll": bool(cond_i),
        "cond_ii_some_superset_beats_msp": bool(cond_ii),
        "jointly_falsified": bool((not cond_i) and (not cond_ii)),
        "proceed_to_full_benchmark": bool(cond_i or cond_ii),
    }
    return {"cells_methods": cell_methods, "cells_incremental": cell_incr,
            "aggregated": agg, "verdict": verdict}


# --------------------------------------------------------------------------- #
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    args = ap.parse_args()
    cfg = yaml.safe_load(open(args.config))
    mdir = ROOT / "results" / "metrics"
    mdir.mkdir(parents=True, exist_ok=True)

    blocks, meta, n = load_pools(cfg)
    print(f"pooled rows n={n}  overall acc={meta['correct'].mean():.4f}")

    print("=== Pilot A: calibration on seen data ===")
    A, best_cal = pilot_A(blocks, meta, n, cfg)
    print(f"  selected calibrator (min pool-val NLL for m7_core): {best_cal}")
    for k, v in A["methods"].items():
        print(f"  {k:34s} brier={v['brier']:.4f} nll={v['nll']:.4f} ece={v['ece']:.4f} "
              f"auroc={v['err_auroc']:.4f} pcp_std={v['pcp_std']:.3f}")

    print("=== Pilot B/C: leave-one-shift-family-out (gate) ===")
    BC = pilot_BC(blocks, meta, cfg, best_cal)
    for k, d in BC["aggregated"].items():
        print(f"  {k:44s} mean={d['mean']:+.5f}  95%CI=[{d['lo']:+.5f},{d['hi']:+.5f}]  (neg {d['n_neg']}/{d['n']})")
    print("  VERDICT:", json.dumps(BC["verdict"], indent=2))

    json.dump({"pilot_A": A, "pilot_BC": BC, "selected_calibrator": best_cal},
              open(mdir / "pilot_results.json", "w"), indent=2)
    print(f"written {mdir/'pilot_results.json'}")


if __name__ == "__main__":
    main()
