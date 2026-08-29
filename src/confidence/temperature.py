import torch
import torch.nn as nn


class TemperatureScaler(nn.Module):
    def __init__(self):
        super().__init__()
        self.log_temperature = nn.Parameter(torch.zeros(1))

    @property
    def temperature(self):
        return torch.exp(self.log_temperature)

    def forward(self, logits):
        return logits / self.temperature


def fit_temperature(val_logits: torch.Tensor, val_labels: torch.Tensor, max_iter: int = 50, lr: float = 0.01):
    """Fit scalar T via L-BFGS on classifier validation logits ONLY (purpose B).
    Freeze and return afterward. Never refit per evaluation distribution."""
    scaler = TemperatureScaler()
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.LBFGS([scaler.log_temperature], lr=lr, max_iter=max_iter)

    def closure():
        optimizer.zero_grad()
        loss = criterion(scaler(val_logits), val_labels)
        loss.backward()
        return loss

    optimizer.step(closure)
    T = scaler.temperature.item()
    for p in scaler.parameters():
        p.requires_grad = False
    return T
