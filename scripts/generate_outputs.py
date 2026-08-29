"""Phase 9 -- plots, failure analysis, bootstrap CIs, final tables, from
the CSVs produced by run_benchmark.py.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.evaluation.metrics import brier_score, error_auroc, nll

MET = ROOT / "results" / "metrics"
PLOT = ROOT / "results" / "plots"
FAIL = ROOT / "results" / "failure_analysis"
for d in (PLOT, FAIL):
    d.mkdir(parents=True, exist_ok=True)

HEADLINE = ["msp_raw", "msp_platt", "temp_msp", "entropy", "mc_dropout", "ensemble_entropy",
            "m6_published", "simple_unc_logreg_cal", "m6_behavior_ensemble_logreg_cal",
            "m7_core_logreg_cal", "m7_core_mlp_cal", "m7_core_geom_logreg_cal"]
UNSEEN = tuple(f"{f}_sev{s}" for f in ("contrast", "occlusion")
               for s in ({"contrast": [0.3, 0.5, 0.7], "occlusion": [4, 8, 12]}[f]))


def load_samples():
    p = ROOT / "results" / "raw" / "pcp_samples_seed1.npz"
    if not p.exists():
        return {}
    z = np.load(p)
    out = {}
    for k in z.files:
        method, cond, kind = k.split("__")
        out.setdefault(method, {}).setdefault(cond, {})[kind] = z[k]
    return out


# ---------------------------------------------------------------- reliability
def reliability_plot(bins_df, conditions, fname, title):
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.plot([0, 1], [0, 1], "k--", lw=1, alpha=0.6)
    for method in ("msp_raw", "msp_platt", "m7_core_logreg_cal", "m7_core_mlp_cal"):
        d = bins_df[(bins_df.method == method) & (bins_df.condition.isin(conditions))]
        if d.empty:
            continue
        g = d.groupby("bin_lo").apply(
            lambda x: pd.Series({
                "pred": np.average(x.predicted_mean, weights=x.n.clip(lower=1)),
                "emp": np.average(x.empirical_correct, weights=x.n.clip(lower=1)),
                "n": x.n.sum()}), include_groups=False).reset_index()
        g = g[g.n > 0]
        ax.plot(g.pred, g.emp, "o-", ms=4, label=method)
    ax.set_xlabel("predicted P(correct)"); ax.set_ylabel("empirical accuracy")
    ax.set_title(title); ax.legend(fontsize=7); ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    fig.tight_layout(); fig.savefig(PLOT / fname, dpi=120); plt.close(fig)


# ---------------------------------------------------------------- main
def main():
    df = pd.read_csv(MET / "correctness_metrics.csv")
    bins = pd.read_csv(MET / "probability_bins.csv")
    samples = load_samples()

    # ---- reliability diagrams
    reliability_plot(bins, ["clean"], "reliability_clean.png", "Reliability — clean MNIST test")
    reliability_plot(bins, list(UNSEEN), "reliability_unseen.png", "Reliability — unseen shifts (contrast+occlusion)")
    reliability_plot(bins, ["fashion_ood", "kmnist_ood", "emnist_ood"], "reliability_ood.png",
                     "Reliability — semantic OOD")

    # ---- risk-coverage (from risk@coverage columns, unseen mean)
    rc_cols = [c for c in df.columns if c.startswith("risk@")]
    covs = sorted(float(c.split("@")[1]) for c in rc_cols)
    fig, ax = plt.subplots(figsize=(6, 4))
    sub = df[df.condition.isin(UNSEEN)]
    for m in ("msp_raw", "msp_platt", "m6_behavior_ensemble_logreg_cal", "m7_core_logreg_cal", "m7_core_mlp_cal"):
        d = sub[sub.method == m]
        if d.empty:
            continue
        ys = [d[f"risk@{c}"].mean() for c in covs]
        ax.plot(covs, ys, "o-", ms=4, label=m)
    ax.set_xlabel("coverage"); ax.set_ylabel("risk (error rate on retained)")
    ax.set_title("Risk–coverage — unseen-shift mean"); ax.legend(fontsize=7)
    fig.tight_layout(); fig.savefig(PLOT / "risk_coverage.png", dpi=120); plt.close(fig)

    # ---- AUROC bar by condition group
    def grp(c):
        return "clean" if c == "clean" else ("unseen" if c.startswith(("contrast", "occlusion")) else c)
    df["cg"] = df.condition.map(grp)
    piv = df[df.method.isin(HEADLINE)].pivot_table(index="method", columns="cg", values="err_auroc")
    fig, ax = plt.subplots(figsize=(9, 4))
    piv.reindex([m for m in HEADLINE if m in piv.index]).plot.bar(ax=ax)
    ax.set_ylabel("error-AUROC"); ax.set_ylim(0.5, 1.0)
    ax.set_title("Error-AUROC by method and condition group"); ax.legend(fontsize=7)
    fig.tight_layout(); fig.savefig(PLOT / "correctness_roc.png", dpi=120); plt.close(fig)

    # ---- probability histograms (seed 1)
    if samples:
        fig, axes = plt.subplots(1, 3, figsize=(12, 3.4), sharey=True)
        for ax, cond, ttl in zip(axes, ["clean", "contrast_sev0.5", "fashion_ood"],
                                 ["clean", "contrast 0.5", "Fashion OOD"]):
            for m in ("msp_platt", "m7_core_mlp_cal"):
                if m in samples and cond in samples[m]:
                    ax.hist(samples[m][cond]["pcp"], bins=40, alpha=0.55, label=m, density=True)
            ax.set_title(ttl); ax.set_xlabel("PCP")
        axes[0].legend(fontsize=7)
        fig.tight_layout(); fig.savefig(PLOT / "probability_histograms.png", dpi=120); plt.close(fig)

    # ---- calibration-transfer plot
    ct = pd.read_csv(MET / "calibration_transfer.csv")
    order = ["ID_clean", "unseen_shift", "fashion_ood", "kmnist_ood", "emnist_ood"]
    fig, ax = plt.subplots(figsize=(8, 4))
    for m in ("msp_raw", "msp_platt", "m6_behavior_ensemble_logreg_cal", "m7_core_logreg_cal", "m7_core_mlp_cal"):
        d = ct[ct.method == m].set_index("cgroup").reindex(order)
        ax.plot(range(len(order)), d["ece"].values, "o-", ms=5, label=m)
    ax.set_xticks(range(len(order))); ax.set_xticklabels(order, rotation=20, fontsize=8)
    ax.set_ylabel("ECE"); ax.set_title("Calibration transfer (ECE)"); ax.legend(fontsize=7)
    fig.tight_layout(); fig.savefig(PLOT / "calibration_transfer.png", dpi=120); plt.close(fig)

    # ---------------- bootstrap CIs: headline pairs, unseen (seed x cond) ----
    def paired_ci(a, b, metric, rng_seed=0):
        piv = df[df.condition.isin(UNSEEN)].pivot_table(index=["seed", "condition"], columns="method", values=metric)
        if a not in piv or b not in piv:
            return None
        d = (piv[a] - piv[b]).dropna().values
        rng = np.random.default_rng(rng_seed)
        boot = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(5000)]
        return {"mean": float(d.mean()), "lo": float(np.percentile(boot, 2.5)),
                "hi": float(np.percentile(boot, 97.5)), "n": int(len(d))}

    ci_rows = []
    for a in ("m7_core_logreg_cal", "m7_core_mlp_cal", "m6_behavior_ensemble_logreg_cal"):
        for b in ("msp_raw", "msp_platt", "temp_msp"):
            for metric in ("brier", "nll", "ece", "err_auroc", "err_auprc", "aurc"):
                r = paired_ci(a, b, metric)
                if r:
                    ci_rows.append({"a": a, "b": b, "metric": metric, **r})
    pd.DataFrame(ci_rows).to_csv(MET / "bootstrap_ci.csv", index=False)

    # ---------------- failure analysis (seed 1 samples) ----
    if samples:
        cw, wr, disagree = [], [], []
        for cond in samples.get("m7_core_mlp_cal", {}):
            pm7 = samples["m7_core_mlp_cal"][cond]["pcp"]; y = samples["m7_core_mlp_cal"][cond]["y"]
            pmsp = samples["msp_platt"][cond]["pcp"]
            cw_idx = np.where((y == 0) & (pm7 > 0.9))[0]
            wr_idx = np.where((y == 1) & (pm7 < 0.1))[0]
            cw.append({"condition": cond, "n_confidently_wrong": int(len(cw_idx)),
                       "n_total": int(len(y)), "rate": float(len(cw_idx) / len(y))})
            wr.append({"condition": cond, "n_wrongly_rejected": int(len(wr_idx)),
                       "n_correct": int((y == 1).sum()),
                       "rate": float(len(wr_idx) / max((y == 1).sum(), 1))})
            dis = np.where(np.abs(pm7 - pmsp) > 0.4)[0]
            if len(dis):
                m7_conf_side_right = float(((pm7[dis] > 0.5) == (y[dis] == 1)).mean())
                msp_conf_side_right = float(((pmsp[dis] > 0.5) == (y[dis] == 1)).mean())
            else:
                m7_conf_side_right = msp_conf_side_right = float("nan")
            disagree.append({"condition": cond, "n_disagree_gt0.4": int(len(dis)),
                             "m7_side_accuracy": m7_conf_side_right,
                             "msp_side_accuracy": msp_conf_side_right})
        pd.DataFrame(cw).to_csv(FAIL / "confidently_wrong.csv", index=False)
        pd.DataFrame(wr).to_csv(FAIL / "incorrectly_rejected.csv", index=False)
        pd.DataFrame(disagree).to_csv(FAIL / "baseline_disagreements.csv", index=False)

    calib_fail = bins[(bins.n >= 30) & (bins.gap.abs() > 0.25)]
    calib_fail.to_csv(FAIL / "calibration_failures.csv", index=False)

    print("generate_outputs: wrote plots ->", PLOT)
    print("  bootstrap_ci.csv, failure_analysis/*.csv")
    # console: headline unseen-mean table
    piv = (df[df.condition.isin(UNSEEN)].groupby("method")[
        ["brier", "nll", "ece", "adaece", "err_auroc", "err_auprc", "aurc", "pcp_std"]].mean())
    print("\n=== unseen-shift mean ===")
    print(piv.reindex([m for m in HEADLINE if m in piv.index]).round(4).to_string())


if __name__ == "__main__":
    main()
