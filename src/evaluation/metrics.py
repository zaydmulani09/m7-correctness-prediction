import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score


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
