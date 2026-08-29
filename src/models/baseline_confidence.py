import torch
import torch.nn as nn


class M3Confidence(nn.Module):
    """Faithful replica of M3's confidence architecture: 168 -> Linear(128)
    -> LayerNorm -> ReLU -> Dropout(0.2) -> Linear(64) -> ReLU -> Linear(1)."""

    def __init__(self, in_dim: int = 168, hidden1: int = 128, hidden2: int = 64, dropout: float = 0.2):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden1),
            nn.LayerNorm(hidden1),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden1, hidden2),
            nn.ReLU(),
            nn.Linear(hidden2, 1),
        )

    def forward(self, x):
        return self.net(x).squeeze(-1)

    def predict_proba(self, x):
        with torch.no_grad():
            return torch.sigmoid(self.forward(x))


class M4UncertaintyNet(nn.Module):
    """Faithful replica of M4's uncertainty architecture: in_dim ->
    Linear(128) -> LayerNorm -> ReLU -> Dropout(0.2) -> Linear(64) ->
    LayerNorm -> ReLU -> Dropout(0.2) -> Linear(32) -> ReLU -> Linear(1)."""

    def __init__(self, in_dim: int, hidden1: int = 128, hidden2: int = 64, hidden3: int = 32, dropout: float = 0.2):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden1),
            nn.LayerNorm(hidden1),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden1, hidden2),
            nn.LayerNorm(hidden2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden2, hidden3),
            nn.ReLU(),
            nn.Linear(hidden3, 1),
        )

    def forward(self, x):
        return self.net(x).squeeze(-1)

    def predict_proba(self, x):
        with torch.no_grad():
            return torch.sigmoid(self.forward(x))
