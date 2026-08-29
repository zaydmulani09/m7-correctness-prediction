"""M6 confidence model wrappers: logistic regression (the designated
'simplest model', considered primary if competitive), a small MLP, and
gradient-boosted trees, all behind a single fit/predict_proba interface
so the rest of the pipeline is model-agnostic."""
import numpy as np
import torch
import torch.nn as nn
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression


class LogRegConfidence:
    def __init__(self, seed: int, **kwargs):
        self.model = LogisticRegression(max_iter=2000, random_state=seed, class_weight="balanced")

    def fit(self, X: torch.Tensor, y: torch.Tensor, X_val=None, y_val=None):
        self.model.fit(X.numpy(), y.numpy())
        return self

    def predict_proba(self, X: torch.Tensor) -> np.ndarray:
        return self.model.predict_proba(X.numpy())[:, 1]


class GBTConfidence:
    def __init__(self, seed: int, **kwargs):
        self.model = GradientBoostingClassifier(n_estimators=100, max_depth=3, random_state=seed)

    def fit(self, X: torch.Tensor, y: torch.Tensor, X_val=None, y_val=None):
        self.model.fit(X.numpy(), y.numpy())
        return self

    def predict_proba(self, X: torch.Tensor) -> np.ndarray:
        return self.model.predict_proba(X.numpy())[:, 1]


class M6ConfidenceMLP(nn.Module):
    """Small MLP, comparable scale to M3/M4's confidence nets:
    in_dim -> Linear(64) -> ReLU -> Dropout -> Linear(32) -> ReLU -> Linear(1)."""

    def __init__(self, in_dim: int, hidden1: int = 64, hidden2: int = 32, dropout: float = 0.2):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden1), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(hidden1, hidden2), nn.ReLU(),
            nn.Linear(hidden2, 1),
        )

    def forward(self, x):
        return self.net(x).squeeze(-1)


class MLPConfidence:
    def __init__(self, seed: int, in_dim: int, cfg: dict):
        self.seed = seed
        self.in_dim = in_dim
        self.cfg = cfg
        self.model = None
        self.mean = None
        self.std = None

    def fit(self, X: torch.Tensor, y: torch.Tensor, X_val: torch.Tensor, y_val: torch.Tensor):
        from sklearn.metrics import roc_auc_score
        import copy

        torch.manual_seed(self.seed)
        self.mean = X.mean(dim=0, keepdim=True)
        self.std = X.std(dim=0, keepdim=True).clamp(min=1e-6)
        Xn = (X - self.mean) / self.std
        Xvn = (X_val - self.mean) / self.std

        self.model = M6ConfidenceMLP(self.in_dim, self.cfg["hidden1"], self.cfg["hidden2"], self.cfg["dropout"])
        n_pos = y.sum().item()
        n_neg = y.numel() - n_pos
        pos_weight = torch.tensor(n_neg / max(n_pos, 1.0))
        criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
        optimizer = torch.optim.Adam(self.model.parameters(), lr=self.cfg["lr"], weight_decay=self.cfg.get("weight_decay", 0.0))
        gen = torch.Generator().manual_seed(self.seed)

        best_auroc, best_state, no_improve = -1.0, None, 0
        n = Xn.shape[0]
        for epoch in range(self.cfg["epochs"]):
            self.model.train()
            perm = torch.randperm(n, generator=gen)
            for start in range(0, n, self.cfg["batch_size"]):
                idx = perm[start:start + self.cfg["batch_size"]]
                optimizer.zero_grad()
                loss = criterion(self.model(Xn[idx]), y[idx])
                loss.backward()
                optimizer.step()
            self.model.eval()
            with torch.no_grad():
                val_probs = torch.sigmoid(self.model(Xvn)).numpy()
            yv = y_val.numpy()
            auroc = 0.5 if yv.min() == yv.max() else roc_auc_score(yv, val_probs)
            if auroc > best_auroc:
                best_auroc, best_state, no_improve = auroc, copy.deepcopy(self.model.state_dict()), 0
            else:
                no_improve += 1
                if no_improve >= self.cfg["patience"]:
                    break
        self.model.load_state_dict(best_state)
        self.model.eval()
        return self

    def predict_proba(self, X: torch.Tensor) -> np.ndarray:
        Xn = (X - self.mean) / self.std
        with torch.no_grad():
            return torch.sigmoid(self.model(Xn)).numpy()


MODEL_CTORS = {"logreg": LogRegConfidence, "mlp": MLPConfidence, "gbt": GBTConfidence}
