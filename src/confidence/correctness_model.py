"""M7 correctness predictors. Output a scalar in [0, 1] = P(correct).

Key difference from M6 (this is the H_A intervention):
  * NO class rebalancing (no class_weight, no pos_weight) -> outputs
    respect the true base rate.
  * Trained with a proper scoring rule (log loss).
  * A post-hoc calibration map (src/confidence/calibration.py) is fit
    separately on held-out correctness-model validation data.

Target convention in M7: y = 1 if the classifier prediction is CORRECT,
0 if incorrect (opposite of M6's "incorrect" indicator).

Only two models total (M7_DESIGN.md Sec 6, "small enough to interpret"):
  * logreg  -- the simple model
  * mlp     -- the one strong model
"""
import copy

import numpy as np
import torch
import torch.nn as nn
from sklearn.linear_model import LogisticRegression

EPS = 1e-6


def _nll(p, y):
    p = np.clip(p, EPS, 1 - EPS)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


class LogRegCorrectness:
    """L2 logistic regression, C chosen by validation NLL. No class_weight."""
    kind = "logreg"

    def __init__(self, seed=0, cfg=None):
        self.seed = seed
        self.Cs = (cfg or {}).get("C_grid", [0.01, 0.1, 1.0, 10.0])
        self.model = None
        self.C_ = None
        self.mean_ = None
        self.std_ = None

    def fit(self, X, y, X_val, y_val):
        X = np.asarray(X, dtype=float); y = np.asarray(y, dtype=int)
        Xv = np.asarray(X_val, dtype=float); yv = np.asarray(y_val, dtype=int)
        self.mean_ = X.mean(axis=0, keepdims=True)
        self.std_ = X.std(axis=0, keepdims=True).clip(min=1e-6)
        Xn, Xvn = (X - self.mean_) / self.std_, (Xv - self.mean_) / self.std_
        best = None
        for C in self.Cs:
            m = LogisticRegression(C=C, max_iter=2000, random_state=self.seed)
            m.fit(Xn, y)
            p = m.predict_proba(Xvn)[:, 1]
            nll = _nll(p, yv)
            if best is None or nll < best[0]:
                best = (nll, C, m)
        self.C_, self.model = best[1], best[2]
        return self

    def predict_proba(self, X):
        Xn = (np.asarray(X, dtype=float) - self.mean_) / self.std_
        return self.model.predict_proba(Xn)[:, 1]


class _MLP(nn.Module):
    def __init__(self, in_dim, h1=64, h2=32, dropout=0.2):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Linear(in_dim, h1), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(h1, h2), nn.ReLU(),
            nn.Linear(h2, 1),
        )

    def forward(self, x):
        return self.net(x).squeeze(-1)


class MLPCorrectness:
    """Small MLP, BCE (no pos_weight), early-stop on validation NLL."""
    kind = "mlp"

    def __init__(self, seed=0, cfg=None):
        cfg = cfg or {}
        self.seed = seed
        self.h1 = cfg.get("hidden1", 64)
        self.h2 = cfg.get("hidden2", 32)
        self.dropout = cfg.get("dropout", 0.2)
        self.lr = cfg.get("lr", 1e-3)
        self.epochs = cfg.get("epochs", 60)
        self.batch_size = cfg.get("batch_size", 256)
        self.patience = cfg.get("patience", 8)
        self.weight_decay = cfg.get("weight_decay", 0.0)
        self.model = None
        self.mean_ = None
        self.std_ = None

    def fit(self, X, y, X_val, y_val):
        torch.manual_seed(self.seed)
        X = torch.as_tensor(np.asarray(X), dtype=torch.float32)
        y = torch.as_tensor(np.asarray(y), dtype=torch.float32)
        Xv = torch.as_tensor(np.asarray(X_val), dtype=torch.float32)
        yv = torch.as_tensor(np.asarray(y_val), dtype=torch.float32)
        self.mean_ = X.mean(dim=0, keepdim=True)
        self.std_ = X.std(dim=0, keepdim=True).clamp(min=1e-6)
        Xn, Xvn = (X - self.mean_) / self.std_, (Xv - self.mean_) / self.std_

        self.model = _MLP(X.shape[1], self.h1, self.h2, self.dropout)
        opt = torch.optim.Adam(self.model.parameters(), lr=self.lr, weight_decay=self.weight_decay)
        loss_fn = nn.BCEWithLogitsLoss()  # NO pos_weight
        gen = torch.Generator().manual_seed(self.seed)
        best = (np.inf, None); no_improve = 0
        n = Xn.shape[0]
        for _ in range(self.epochs):
            self.model.train()
            perm = torch.randperm(n, generator=gen)
            for s in range(0, n, self.batch_size):
                idx = perm[s:s + self.batch_size]
                opt.zero_grad()
                loss_fn(self.model(Xn[idx]), y[idx]).backward()
                opt.step()
            self.model.eval()
            with torch.no_grad():
                pv = torch.sigmoid(self.model(Xvn)).numpy()
            nll = _nll(pv, yv.numpy())
            if nll < best[0] - 1e-5:
                best = (nll, copy.deepcopy(self.model.state_dict())); no_improve = 0
            else:
                no_improve += 1
                if no_improve >= self.patience:
                    break
        self.model.load_state_dict(best[1])
        self.model.eval()
        return self

    def predict_proba(self, X):
        X = torch.as_tensor(np.asarray(X), dtype=torch.float32)
        Xn = (X - self.mean_) / self.std_
        with torch.no_grad():
            return torch.sigmoid(self.model(Xn)).numpy()


MODEL_CTORS = {"logreg": LogRegCorrectness, "mlp": MLPCorrectness}
