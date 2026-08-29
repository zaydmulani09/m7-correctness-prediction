"""Paired statistical comparisons between methods.

Two distinct comparisons are implemented, and must not be confused:

1. `paired_bootstrap_diff` -- WITHIN one seed and one condition, using
   the same held-out examples for both methods (a true paired
   comparison), bootstrap resampling example indices with replacement,
   computing metric(A) - metric(B) at each resample. 1000 resamples, 95% CI.

2. `paired_sign_test_across_seeds` -- ACROSS the 3 seeds, comparing each
   method's per-seed metric value. With only n=3 seeds this has very low
   statistical power; results are reported descriptively (how many of 3
   seeds favor A) rather than treated as a rigorously significant test.
   A Wilcoxon signed-rank test is also reported where scipy can compute
   it, but flagged as underpowered at n=3 -- it should not be
   over-interpreted. No p-value here should be read as strong evidence
   either way; it is reported for transparency, not as a claim of
   significance. Family-wise correction: Bonferroni across the number of
   pairwise method comparisons actually run in the report, alpha=0.05
   before correction.
"""
import numpy as np

try:
    from scipy.stats import wilcoxon
    _HAVE_SCIPY = True
except ImportError:
    _HAVE_SCIPY = False


def paired_bootstrap_diff(metric_fn, conf_a: np.ndarray, conf_b: np.ndarray, correct: np.ndarray,
                           n_resamples: int = 1000, ci: float = 0.95, seed: int = 0) -> dict:
    rng = np.random.default_rng(seed)
    n = len(correct)
    diffs = []
    for _ in range(n_resamples):
        idx = rng.integers(0, n, size=n)
        try:
            val_a = metric_fn(conf_a[idx], correct[idx])
            val_b = metric_fn(conf_b[idx], correct[idx])
        except Exception:
            continue
        d = val_a - val_b
        if d == d:
            diffs.append(d)
    if not diffs:
        return {"mean_diff": float("nan"), "lower": float("nan"), "upper": float("nan"), "n": 0}
    diffs = np.array(diffs)
    alpha = 1 - ci
    return {
        "mean_diff": float(diffs.mean()),
        "lower": float(np.percentile(diffs, 100 * alpha / 2)),
        "upper": float(np.percentile(diffs, 100 * (1 - alpha / 2))),
        "n": len(diffs),
    }


def paired_sign_test_across_seeds(values_a, values_b, bonferroni_n: int = 1, alpha: float = 0.05) -> dict:
    """values_a/values_b: per-seed metric values (same seeds, same order)."""
    values_a = np.array(values_a, dtype=float)
    values_b = np.array(values_b, dtype=float)
    diffs = values_a - values_b
    n_favor_a = int((diffs > 0).sum())
    n_favor_b = int((diffs < 0).sum())
    n_tied = int((diffs == 0).sum())

    result = {
        "n_seeds": len(diffs),
        "n_favor_a": n_favor_a,
        "n_favor_b": n_favor_b,
        "n_tied": n_tied,
        "mean_diff": float(diffs.mean()),
        "wilcoxon_p": None,
        "wilcoxon_note": "underpowered at n=3 seeds; reported for transparency only, not as strong evidence",
        "alpha": alpha,
        "bonferroni_corrected_alpha": alpha / bonferroni_n,
    }
    if _HAVE_SCIPY and len(diffs) >= 3 and not np.allclose(diffs, 0):
        try:
            stat, p = wilcoxon(values_a, values_b)
            result["wilcoxon_p"] = float(p)
        except Exception:
            pass
    return result
