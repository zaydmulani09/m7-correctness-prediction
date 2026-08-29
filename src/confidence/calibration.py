"""Post-hoc calibration maps for M7 (M7_DESIGN.md Sec 6 / ref: Guo 2017,
Kull 2017). Every calibrator is fit ONLY on correctness-model validation
data (scores + binary correctness) and frozen before locked evaluation.

All calibrators map a raw score s in [0, 1] (interpreted as P(correct))
to a calibrated probability in (0, 1).
"""
import numpy as np
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression

EPS = 1e-6


def _logit(p):
    p = np.clip(p, EPS, 1 - EPS)
    return np.log(p / (1 - p))


class IdentityCalibrator:
    name = "identity"

    def fit(self, scores, correct):
        return self

    def predict(self, scores):
        return np.clip(np.asarray(scores, dtype=float), EPS, 1 - EPS)


class TemperatureCalibrator:
    """Single scalar T on the score's logit: sigmoid(logit(s) / T)."""
    name = "temperature"

    def __init__(self):
        self.T = 1.0

    def fit(self, scores, correct):
        z = _logit(np.asarray(scores, dtype=float))
        y = np.asarray(correct, dtype=float)
        grid = np.concatenate([np.linspace(0.2, 5.0, 96), np.linspace(5.0, 20.0, 16)])
        best_nll, best_T = np.inf, 1.0
        for T in grid:
            p = 1.0 / (1.0 + np.exp(-z / T))
            p = np.clip(p, EPS, 1 - EPS)
            nll = -np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))
            if nll < best_nll:
                best_nll, best_T = nll, T
        self.T = float(best_T)
        return self

    def predict(self, scores):
        z = _logit(np.asarray(scores, dtype=float))
        return np.clip(1.0 / (1.0 + np.exp(-z / self.T)), EPS, 1 - EPS)


class PlattCalibrator:
    """Logistic regression on the score's logit (a + b * logit(s))."""
    name = "platt"

    def __init__(self):
        self.lr = LogisticRegression(C=1e6, solver="lbfgs", max_iter=1000)

    def fit(self, scores, correct):
        X = _logit(np.asarray(scores, dtype=float)).reshape(-1, 1)
        y = np.asarray(correct, dtype=int)
        if len(np.unique(y)) < 2:
            self._const = float(y.mean())
            return self
        self._const = None
        self.lr.fit(X, y)
        return self

    def predict(self, scores):
        if getattr(self, "_const", None) is not None:
            return np.full(len(scores), np.clip(self._const, EPS, 1 - EPS))
        X = _logit(np.asarray(scores, dtype=float)).reshape(-1, 1)
        return np.clip(self.lr.predict_proba(X)[:, 1], EPS, 1 - EPS)


class IsotonicCalibrator:
    name = "isotonic"

    def __init__(self):
        self.iso = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0)

    def fit(self, scores, correct):
        self.iso.fit(np.asarray(scores, dtype=float), np.asarray(correct, dtype=float))
        return self

    def predict(self, scores):
        return np.clip(self.iso.predict(np.asarray(scores, dtype=float)), EPS, 1 - EPS)


class BetaCalibrator:
    """Kull et al. 2017 beta calibration: logistic regression on
    [log s, -log(1 - s)]; 3 effective parameters."""
    name = "beta"

    def __init__(self):
        self.lr = LogisticRegression(C=1e6, solver="lbfgs", max_iter=1000)

    def _design(self, s):
        s = np.clip(np.asarray(s, dtype=float), EPS, 1 - EPS)
        return np.stack([np.log(s), -np.log(1 - s)], axis=1)

    def fit(self, scores, correct):
        y = np.asarray(correct, dtype=int)
        if len(np.unique(y)) < 2:
            self._const = float(y.mean())
            return self
        self._const = None
        self.lr.fit(self._design(scores), y)
        return self

    def predict(self, scores):
        if getattr(self, "_const", None) is not None:
            return np.full(len(scores), np.clip(self._const, EPS, 1 - EPS))
        return np.clip(self.lr.predict_proba(self._design(scores))[:, 1], EPS, 1 - EPS)


CALIBRATORS = {
    "identity": IdentityCalibrator,
    "temperature": TemperatureCalibrator,
    "platt": PlattCalibrator,
    "isotonic": IsotonicCalibrator,
    "beta": BetaCalibrator,
}


def select_calibrator(scores_val, correct_val, candidates=("identity", "temperature", "platt", "isotonic", "beta"),
                      metric="nll"):
    """Fit each candidate on (scores_val, correct_val) and pick the one
    with the best *validation* metric. Model selection on val only."""
    y = np.asarray(correct_val, dtype=float)
    best = None
    results = {}
    for key in candidates:
        cal = CALIBRATORS[key]().fit(scores_val, correct_val)
        p = np.clip(cal.predict(scores_val), EPS, 1 - EPS)
        nll = -np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))
        brier = np.mean((p - y) ** 2)
        score = nll if metric == "nll" else brier
        results[key] = {"nll": float(nll), "brier": float(brier)}
        if best is None or score < best[1]:
            best = (key, score, cal)
    return best[0], best[2], results
