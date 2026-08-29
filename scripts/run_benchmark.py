"""Phase 7 -- the frozen full locked benchmark (M7_DESIGN.md Sec 9.2-9.8).

Runs ONLY if the pilot gate did not trip. Trains every correctness
predictor on the pooled SEEN data (never locked data); evaluates on the
cached locked conditions from build_eval_features.py.

Outputs (results/metrics/):
  correctness_metrics.csv   per method x condition x classifier-seed
  calibration_metrics.csv  Brier/NLL/ECE/AUROC/AURC at ID/seen/unseen/OOD
  loco_results.csv          same-classifier vs held-out-classifier
  incremental_value.csv     nested ladder vs MSP / Platt-MSP
  probability_bins.csv      decile predicted-vs-empirical
  ood_detection.csv         task-A AUROC/AUPRC/FPR95 (reported separately)
  bootstrap_ci.csv          headline paired comparisons
  raw_results.json
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.confidence.calibration import CALIBRATORS
from src.confidence.correctness_model import MODEL_CTORS
from src.confidence.feature_configs import INCREMENTAL_LADDER, PILOT_CONFIGS, assemble, assemble_blocks
from src.confidence.pool_ops import compute_group_ids, grouped_split_indices
from src.confidence.temperature import fit_temperature
from src.evaluation.metrics import (
    accuracy, adaptive_ece, brier_score, calibration_slope_intercept, error_auprc,
    error_auroc, expected_calibration_error, nll, probability_bins, score_spread,
)
from src.evaluation.ood import fpr_at_95_tpr, ood_auprc, ood_auroc
from src.evaluation.selective import aurc, eaurc, risk_at_coverage

BLOCK_KEYS = ["msp", "behavior", "ensemble", "geometry", "response", "single_unc"]
# MLP is the secondary "does capacity help" check; run it only on the
# headline config (logreg is the primary model on all 11) -- compute-
# scoping decision, M7_DESIGN.md Sec 15.
MLP_CONFIGS = ["m7_core"]
HEADLINE = ["msp_raw", "msp_platt", "temp_msp", "entropy", "mc_dropout", "ensemble_entropy",
            "m6_published", "simple_unc_logreg_cal", "m6_behavior_ensemble_logreg_cal",
            "m7_core_logreg_cal", "m7_core_mlp_cal", "m7_core_geom_logreg_cal"]


# --------------------------------------------------------------------------- #
def load_pool(cfg, seeds):
    pools = [torch.load(ROOT / "results" / "raw" / f"pool_seed{s}.pt", weights_only=False) for s in seeds]
    blocks = {k: np.concatenate([p[k].numpy() for p in pools], axis=0) for k in BLOCK_KEYS}
    correct = np.concatenate([p["labels_correct"].numpy() for p in pools])
    y_true = np.concatenate([p["labels_true"].numpy() for p in pools])
    logits = np.concatenate([p["logits"].numpy() for p in pools], axis=0)
    family = np.concatenate([p["shift_family_id"].numpy() for p in pools])
    n = correct.shape[0]
    groups = compute_group_ids(n).numpy()
    return blocks, correct, y_true, logits, family, groups


def sub(blocks, idx):
    return {k: v[idx] for k, v in blocks.items()}


def gsplit(groups_np, frac, seed):
    a, b = grouped_split_indices(torch.as_tensor(groups_np), frac, seed)
    return a.numpy(), b.numpy()


def all_metrics(pcp, correct, clean_pcp=None, is_ood=False):
    pcp = np.clip(np.asarray(pcp, float), 1e-7, 1 - 1e-7)
    correct = np.asarray(correct, float)
    si = calibration_slope_intercept(pcp, correct)
    m = {
        "acc": accuracy(correct), "brier": brier_score(pcp, correct), "nll": nll(pcp, correct),
        "ece": expected_calibration_error(pcp, correct), "adaece": adaptive_ece(pcp, correct),
        "err_auroc": error_auroc(pcp, correct), "err_auprc": error_auprc(pcp, correct),
        "aurc": aurc(pcp, correct), "eaurc": eaurc(pcp, correct),
        "cal_slope": si["slope"], "cal_intercept": si["intercept"],
        "pcp_std": score_spread(pcp)["std"], "pcp_p5_95": score_spread(pcp)["p5_p95_range"],
    }
    rc = risk_at_coverage(pcp, correct)
    for k, v in rc.items():
        m[f"risk@{k}"] = v
    if is_ood and clean_pcp is not None:
        m["ood_auroc"] = ood_auroc(clean_pcp, pcp)
        m["ood_auprc"] = ood_auprc(clean_pcp, pcp)
        m["ood_fpr95"] = fpr_at_95_tpr(clean_pcp, pcp)
    return m


# --------------------------------------------------------------------------- #
def train_predictors(blocks, correct, groups, cfg, cal_name, configs, mlp_configs, init_seeds):
    """Fit every (config, kind) on pool-train, calibrator on pool-calib.
    Returns dict name -> callable(feature_blocks_dict) -> pcp array."""
    import time as _t
    tr, ca = gsplit(groups, 0.2, 0)
    preds = {}
    for config in configs:
        Xtr, Xca = assemble(sub(blocks, tr), config), assemble(sub(blocks, ca), config)
        ytr, yca = correct[tr], correct[ca]
        i_fit, i_val = gsplit(groups[tr], 0.2, 0)
        kinds = ["logreg"] + (["mlp"] if config in mlp_configs else [])
        for kind in kinds:
            _s = _t.time()
            seeds_here = init_seeds if kind == "mlp" else [0]
            models, cals = [], []
            for s in seeds_here:
                mdl = MODEL_CTORS[kind](seed=s, cfg=cfg["correctness_model"])
                mdl.fit(Xtr[i_fit], ytr[i_fit], Xtr[i_val], ytr[i_val])
                cal = CALIBRATORS[cal_name]().fit(mdl.predict_proba(Xca), yca)
                models.append(mdl); cals.append(cal)

            def make_fn(models, cals, config):
                def fn(fb):
                    X = assemble(fb, config)
                    return np.mean([c.predict(m.predict_proba(X)) for m, c in zip(models, cals)], axis=0)
                return fn
            preds[f"{config}_{kind}_cal"] = make_fn(models, cals, config)
            print(f"  trained {config}_{kind} in {_t.time() - _s:.0f}s", flush=True)
    # Platt-MSP calibrator (fit on pool-calib MSP)
    platt = CALIBRATORS["platt"]().fit(blocks["msp"][ca, 0], correct[ca])
    preds["_platt_msp_cal"] = platt
    return preds


def baseline_scores(cond, T):
    """Non-learned baselines from a locked condition's cached blocks."""
    msp = cond["msp"].numpy()[:, 0]
    ent = cond["single_unc"].numpy()[:, 2]          # normalized_entropy (col 2 of the 20-dim set)
    mc = cond["mc_msp"].numpy()[:, 0]
    ens_ent = cond["ensemble"].numpy()[:, 0]        # ensemble mean_entropy
    logits = torch.tensor(cond["logits"].numpy(), dtype=torch.float32)
    temp_msp = F.softmax(logits / T, dim=-1).max(dim=-1).values.numpy()
    return {
        "msp_raw": msp,
        "temp_msp": temp_msp,
        "entropy": 1.0 - ent,
        "mc_dropout": mc,
        "ensemble_entropy": 1.0 - ens_ent / np.log(10.0),
    }


def cond_blocks(cond):
    return {k: cond[k].numpy() for k in BLOCK_KEYS}


# --------------------------------------------------------------------------- #
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--calibrator", default=None)
    ap.add_argument("--skip-loco", action="store_true")
    ap.add_argument("--seeds", default=None, help="comma list override (default: cfg seed_list)")
    args = ap.parse_args()
    cfg = yaml.safe_load(open(args.config))
    all_seeds = cfg["seed_list"]                       # correctness models ALWAYS train on the full seen pool
    seeds = [int(s) for s in args.seeds.split(",")] if args.seeds else all_seeds  # which eval_seed*.pt / LOCO folds to evaluate
    mdir = ROOT / "results" / "metrics"
    mdir.mkdir(parents=True, exist_ok=True)

    cal_name = args.calibrator or json.load(open(mdir / "pilot_results.json"))["selected_calibrator"]
    print(f"frozen calibrator: {cal_name}")

    evals = {s: torch.load(ROOT / "results" / "raw" / f"eval_seed{s}.pt", weights_only=False) for s in seeds}
    cond_names = list(evals[seeds[0]].keys())

    # ---- M6 published model (class-balanced logreg -> P(incorrect)) ----
    m6_pub = torch.load(ROOT / cfg["m6_repo"] / "results" / "checkpoints" /
                        "m6_behavior_ensemble_logreg.pt", weights_only=False)

    def m6_pub_score(cb):
        # M6 'm6_behavior_ensemble_logreg' was trained on behaviour+ensemble
        # (47 dims), class_weight='balanced', target = P(incorrect).
        ev = np.concatenate([cb["behavior"], cb["ensemble"]], axis=1)
        return 1.0 - m6_pub.predict_proba(torch.tensor(ev, dtype=torch.float32))

    # =============== main benchmark (train on all-seen pool) ===============
    blocks, correct, y_true, logits, family, groups = load_pool(cfg, all_seeds)
    predictors = train_predictors(blocks, correct, groups, cfg, cal_name,
                                  PILOT_CONFIGS, MLP_CONFIGS, cfg["correctness_model"]["init_seeds"])
    platt_msp = predictors.pop("_platt_msp_cal")

    rows, bins_rows, ood_rows = [], [], []
    sample_dump = {}
    raw = {"calibrator": cal_name, "seeds": {}}
    for s in seeds:
        # temperature from this classifier's clean pool logits (= its val set)
        seed_pool = torch.load(ROOT / "results" / "raw" / f"pool_seed{s}.pt", weights_only=False)
        clean_mask = (seed_pool["shift_family_id"].numpy() == 0)
        T = fit_temperature(torch.tensor(seed_pool["logits"].numpy()[clean_mask], dtype=torch.float32),
                            torch.tensor(seed_pool["labels_true"].numpy()[clean_mask], dtype=torch.long))
        raw["seeds"][str(s)] = {"temperature": float(T), "conditions": {}}
        clean_pcp_cache = {}
        # first pass: clean condition, to get clean PCP per method for OOD detection
        for cname in cond_names:
            cond = evals[s][cname]
            cb = cond_blocks(cond)
            y = cond["correct"].numpy()
            method_pcp = dict(baseline_scores(cond, T))
            method_pcp["msp_platt"] = platt_msp.predict(method_pcp["msp_raw"])
            method_pcp["m6_published"] = m6_pub_score(cb)
            for pname, fn in predictors.items():
                method_pcp[pname] = fn(cb)
            if cname == "clean":
                clean_pcp_cache = {k: v.copy() for k, v in method_pcp.items()}
            if s == seeds[0]:
                for pname in ("msp_raw", "msp_platt", "m7_core_logreg_cal", "m7_core_mlp_cal"):
                    if pname in method_pcp:
                        sample_dump.setdefault(pname, {})[cname] = (
                            np.asarray(method_pcp[pname], dtype=np.float32), y.astype(np.int8))
            for pname, pcp in method_pcp.items():
                mm = all_metrics(pcp, y, clean_pcp_cache.get(pname), cond["is_ood"])
                rows.append({"seed": s, "condition": cname, "is_ood": cond["is_ood"],
                             "method": pname, **mm})
                if cond["is_ood"]:
                    ood_rows.append({"seed": s, "condition": cname, "method": pname,
                                     "ood_auroc": mm.get("ood_auroc"), "ood_auprc": mm.get("ood_auprc"),
                                     "ood_fpr95": mm.get("ood_fpr95")})
                if pname in ("msp_raw", "msp_platt", "m7_core_logreg_cal", "m7_core_mlp_cal"):
                    for b in probability_bins(pcp, y):
                        bins_rows.append({"seed": s, "condition": cname, "method": pname, **b})
        print(f"[benchmark seed {s}] done")

    df = pd.DataFrame(rows)
    df.to_csv(mdir / "correctness_metrics.csv", index=False)
    pd.DataFrame(bins_rows).to_csv(mdir / "probability_bins.csv", index=False)
    flat = {f"{m}__{c}__{'pcp' if i == 0 else 'y'}": arr
            for m, cd in sample_dump.items() for c, pair in cd.items()
            for i, arr in enumerate(pair)}
    np.savez_compressed(ROOT / "results" / "raw" / "pcp_samples_seed1.npz", **flat)
    pd.DataFrame(ood_rows).to_csv(mdir / "ood_detection.csv", index=False)

    # ---- calibration-transfer table (mean over seeds) ----
    def group_of(c):
        if c == "clean":
            return "ID_clean"
        if c.startswith(("contrast", "occlusion")):
            return "unseen_shift"
        return c  # each OOD set on its own row
    df["cgroup"] = df["condition"].map(group_of)
    ct = (df.groupby(["method", "cgroup"])[["brier", "nll", "ece", "adaece", "err_auroc", "aurc", "pcp_std"]]
          .mean().reset_index())
    ct.to_csv(mdir / "calibration_metrics.csv", index=False)

    # ---- incremental value (nested ladder, trained on seen pool) ----
    tr, _ = gsplit(groups, 0.2, 0)
    i_fit, _ = gsplit(groups[tr], 0.2, 0)
    from sklearn.linear_model import LogisticRegression
    inc_models = {}
    for name, blist in INCREMENTAL_LADDER:
        X = assemble_blocks(sub(blocks, tr), blist)
        mu, sd = X.mean(0, keepdims=True), X.std(0, keepdims=True).clip(1e-6)
        lr = LogisticRegression(max_iter=2000).fit((X - mu) / sd, correct[tr])
        inc_models[name] = (blist, mu, sd, lr)
    inc_rows = []
    for s in seeds:
        for cname in cond_names:
            cond = evals[s][cname]
            cb = cond_blocks(cond)
            y = cond["correct"].numpy()
            base = None
            for name, (blist, mu, sd, lr) in inc_models.items():
                Xe = assemble_blocks(cb, blist)
                pcp = lr.predict_proba((Xe - mu) / sd)[:, 1]
                mm = all_metrics(pcp, y)
                inc_rows.append({"seed": s, "condition": cname, "model": name,
                                 "nll": mm["nll"], "brier": mm["brier"], "ece": mm["ece"],
                                 "err_auroc": mm["err_auroc"], "err_auprc": mm["err_auprc"]})
    pd.DataFrame(inc_rows).to_csv(mdir / "incremental_value.csv", index=False)

    # =============== LOCO ===============
    if not args.skip_loco:
        loco_rows = []
        for held in seeds:
            tr_seeds = [x for x in all_seeds if x != held]   # leave-one-classifier-out over the full seed set
            b2, c2, _, _, _, g2 = load_pool(cfg, tr_seeds)
            preds2 = train_predictors(b2, c2, g2, cfg, cal_name,
                                      ["m7_core", "m7_core_geom", "m6_behavior_ensemble"],
                                      [], cfg["correctness_model"]["init_seeds"])  # LOCO: logreg only
            preds2.pop("_platt_msp_cal", None)
            for cname in cond_names:
                cond = evals[held][cname]
                cb = cond_blocks(cond); y = cond["correct"].numpy()
                for pname, fn in preds2.items():
                    mm = all_metrics(fn(cb), y)
                    same = df[(df.seed == held) & (df.condition == cname) & (df.method == pname)]
                    loco_rows.append({"held_out": held, "condition": cname, "method": pname,
                                      "loco_brier": mm["brier"], "loco_nll": mm["nll"],
                                      "loco_ece": mm["ece"], "loco_auroc": mm["err_auroc"],
                                      "same_brier": float(same["brier"].mean()) if len(same) else np.nan,
                                      "same_nll": float(same["nll"].mean()) if len(same) else np.nan,
                                      "same_auroc": float(same["err_auroc"].mean()) if len(same) else np.nan})
            print(f"[LOCO held={held}] done")
        pd.DataFrame(loco_rows).to_csv(mdir / "loco_results.csv", index=False)

    json.dump(raw, open(mdir / "raw_results.json", "w"), indent=2)
    # console summary: unseen-shift mean
    piv = (df[df.condition.str.startswith(("contrast", "occlusion"))]
           .groupby("method")[["brier", "nll", "ece", "err_auroc", "err_auprc", "aurc", "pcp_std"]].mean())
    print("\n=== unseen-shift mean (contrast+occlusion) ===")
    print(piv.reindex([m for m in HEADLINE if m in piv.index]).round(4).to_string())
    print(f"\nwritten {mdir}")


if __name__ == "__main__":
    main()
