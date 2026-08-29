import torch
import torch.nn as nn


class SmallCNN(nn.Module):
    """Same architecture as Milestone 3, for direct attribution of any
    M4 improvement to the uncertainty model rather than the classifier.

    Conv(1,16,3)->ReLU->Pool->Conv(16,32,3)->ReLU->Pool->Flatten->
    Linear(1568,128)->ReLU->Dropout(0.5)->Linear(128,10).
    Exposes the 128-dim penultimate representation via return_features.
    """

    def __init__(self, num_classes: int = 10):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 16, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(16, 32, kernel_size=3, padding=1)
        self.pool = nn.MaxPool2d(2, 2)
        self.relu = nn.ReLU()
        self.fc1 = nn.Linear(32 * 7 * 7, 128)
        self.dropout = nn.Dropout(0.5)
        self.fc2 = nn.Linear(128, num_classes)

    def forward(self, x: torch.Tensor, return_features: bool = False):
        x = self.pool(self.relu(self.conv1(x)))
        x = self.pool(self.relu(self.conv2(x)))
        x = x.flatten(1)
        feat = self.relu(self.fc1(x))
        logits = self.fc2(self.dropout(feat))
        if return_features:
            return logits, feat
        return logits

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
