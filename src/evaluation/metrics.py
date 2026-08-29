import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

_EPS = 1e-12

# ---------------------------------------------------------------------------
# Convention (M7): every function below takes `conf` = predicted P(correct)
# in [0, 1] and `correct` = 1/0 correctness indicator. This matches M6's
# "confidence" convention, so M6 baselines drop straight in.
# ---------------------------------------------------------------------------


def accuracy(correct: np.ndarray) -> float:
    return float(np.mean(correct))


def brier_score(confidences: np.ndarray, correct: np.ndarray) -> float:
    return float(np.mean((confidences - correct) ** 2))


def expected_calibration_error(confidences: np.ndarray, correct: np.ndarray, n_bins: int = 15) -> float:
    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(confidences)
    for i in range(n_bins):
        lo, hi = bin_edges[i], bin_edges[i + 1]
        mask = (confidences >= lo) & (confidences <= hi) if i == n_bins - 1 else (confidences >= lo) & (confidences < hi)
        if mask.sum() == 0:
            continue
        bin_conf = confidences[mask].mean()
        bin_acc = correct[mask].mean()
        ece += (mask.sum() / n) * abs(bin_acc - bin_conf)
    return float(ece)


def max_calibration_error(confidences: np.ndarray, correct: np.ndarray, n_bins: int = 15) -> float:
    """MCE: worst-case per-bin |accuracy - confidence| gap (vs ECE's
    weighted-average gap)."""
    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    worst = 0.0
    for i in range(n_bins):
        lo, hi = bin_edges[i], bin_edges[i + 1]
        mask = (confidences >= lo) & (confidences <= hi) if i == n_bins - 1 else (confidences >= lo) & (confidences < hi)
        if mask.sum() == 0:
            continue
        bin_conf = confidences[mask].mean()
        bin_acc = correct[mask].mean()
        worst = max(worst, abs(bin_acc - bin_conf))
    return float(worst)


def error_auroc(confidences: np.ndarray, correct: np.ndarray) -> float:
    """Error detection: incorrect prediction = positive class."""
    incorrect = 1 - correct
    if incorrect.min() == incorrect.max():
        return float("nan")
    score = 1.0 - confidences
    return float(roc_auc_score(incorrect, score))


def error_auprc(confidences: np.ndarray, correct: np.ndarray) -> float:
    incorrect = 1 - correct
    if incorrect.min() == incorrect.max():
        return float("nan")
    score = 1.0 - confidences
    return float(average_precision_score(incorrect, score))


# ---------------------------------------------------------------------------
# M7 additions: probability-quality metrics (primary in M7_DESIGN.md Sec 8).
# ---------------------------------------------------------------------------


def nll(confidences: np.ndarray, correct: np.ndarray) -> float:
    """Negative log-likelihood / log loss of P(correct)."""
    p = np.clip(confidences, _EPS, 1 - _EPS)
    y = correct.astype(float)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def adaptive_ece(confidences: np.ndarray, correct: np.ndarray, n_bins: int = 15) -> float:
    """ECE with equal-MASS bins (each bin holds ~1/n_bins of the points)."""
    n = len(confidences)
    if n == 0:
        return float("nan")
    order = np.argsort(confidences)
    c_sorted = confidences[order]
    y_sorted = correct[order].astype(float)
    edges = np.linspace(0, n, n_bins + 1).astype(int)
    ece = 0.0
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        if hi <= lo:
            continue
        seg_conf = c_sorted[lo:hi].mean()
        seg_acc = y_sorted[lo:hi].mean()
        ece += (hi - lo) / n * abs(seg_acc - seg_conf)
    return float(ece)


def calibration_slope_intercept(confidences: np.ndarray, correct: np.ndarray) -> dict:
    """Logistic fit  correct ~ sigmoid(a + b * logit(conf)).
    Perfect calibration -> slope b = 1, intercept a = 0."""
    from sklearn.linear_model import LogisticRegression

    y = correct.astype(int)
    if len(np.unique(y)) < 2:
        return {"slope": float("nan"), "intercept": float("nan")}
    p = np.clip(confidences, _EPS, 1 - _EPS)
    z = np.log(p / (1 - p)).reshape(-1, 1)
    lr = LogisticRegression(C=1e6, solver="lbfgs", max_iter=1000)
    lr.fit(z, y)
    return {"slope": float(lr.coef_[0, 0]), "intercept": float(lr.intercept_[0])}


def probability_bins(confidences: np.ndarray, correct: np.ndarray, n_bins: int = 10) -> list:
    """Decile table: predicted-vs-empirical correctness per fixed-width bin.
    This is the 'most important test' in M7_DESIGN.md Sec 8.1."""
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    rows = []
    y = correct.astype(float)
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        mask = (confidences >= lo) & (confidences <= hi) if i == n_bins - 1 else (confidences >= lo) & (confidences < hi)
        k = int(mask.sum())
        rows.append({
            "bin_lo": float(lo), "bin_hi": float(hi), "n": k,
            "predicted_mean": float(confidences[mask].mean()) if k else float("nan"),
            "empirical_correct": float(y[mask].mean()) if k else float("nan"),
            "gap": float(y[mask].mean() - confidences[mask].mean()) if k else float("nan"),
        })
    return rows


def score_spread(confidences: np.ndarray) -> dict:
    """Discriminativeness guard (M7_DESIGN.md Sec 10.1.3): a calibrator
    that 'wins' by flattening every score toward the base rate must be
    caught. Report the spread of the predicted probabilities."""
    c = np.asarray(confidences, dtype=float)
    return {
        "std": float(c.std()),
        "p5_p95_range": float(np.percentile(c, 95) - np.percentile(c, 5)),
        "iqr": float(np.percentile(c, 75) - np.percentile(c, 25)),
    }
