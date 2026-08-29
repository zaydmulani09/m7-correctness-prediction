import numpy as np


def risk_coverage_curve(confidences: np.ndarray, correct: np.ndarray):
    order = np.argsort(-confidences)
    sorted_correct = correct[order]
    n = len(sorted_correct)
    cum_errors = np.cumsum(1 - sorted_correct)
    coverage = np.arange(1, n + 1) / n
    risk = cum_errors / np.arange(1, n + 1)
    return coverage, risk


def aurc(confidences: np.ndarray, correct: np.ndarray) -> float:
    coverage, risk = risk_coverage_curve(confidences, correct)
    trapezoid = getattr(np, "trapezoid", None) or np.trapz
    return float(trapezoid(risk, coverage))


def eaurc(confidences: np.ndarray, correct: np.ndarray) -> float:
    observed = aurc(confidences, correct)
    n_correct = int(correct.sum())
    oracle_correct = np.zeros_like(correct)
    oracle_correct[:n_correct] = 1
    oracle_conf = np.linspace(1.0, 0.0, len(correct))
    optimal = aurc(oracle_conf, oracle_correct)
    return float(observed - optimal)


def risk_at_coverage(confidences: np.ndarray, correct: np.ndarray, coverage_levels=(1.0, 0.9, 0.8, 0.7, 0.6, 0.5)) -> dict:
    """Risk (error rate among retained top-confidence fraction) at each
    requested coverage level, by nearest achievable index."""
    coverage, risk = risk_coverage_curve(confidences, correct)
    n = len(coverage)
    out = {}
    for c in coverage_levels:
        idx = min(n - 1, max(0, int(round(c * n)) - 1))
        out[str(c)] = float(risk[idx])
    return out
