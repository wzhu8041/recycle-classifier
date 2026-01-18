"""Model definition for the Organic vs Recyclable image classifier."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class Net(nn.Module):
    """A small CNN for 128x128 RGB images.

    Architecture (from the original notebook):
      Conv(3->16) -> ReLU -> MaxPool
      Conv(16->32) -> ReLU -> MaxPool
      Conv(32->64) -> ReLU -> MaxPool
      AdaptiveAvgPool(4x4)
      FC(64*4*4 -> 500) -> ReLU -> Dropout
      FC(500 -> 2)

    Use `forward(return_probs=True)` to return softmax probabilities.
    """

    def __init__(self, num_classes: int = 2):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 16, 3, padding=1)
        self.conv2 = nn.Conv2d(16, 32, 3, padding=1)
        self.conv3 = nn.Conv2d(32, 64, 3, padding=1)
        self.pool = nn.MaxPool2d(2, 2)
        self.adapt = nn.AdaptiveAvgPool2d((4, 4))
        self.fc1 = nn.Linear(64 * 4 * 4, 500)
        self.fc2 = nn.Linear(500, num_classes)
        self.dropout = nn.Dropout(0.25)

    def forward(self, x: torch.Tensor, return_probs: bool = False) -> torch.Tensor:
        x = self.pool(F.relu(self.conv1(x)))
        x = self.pool(F.relu(self.conv2(x)))
        x = self.pool(F.relu(self.conv3(x)))
        x = self.adapt(x)
        x = x.view(x.size(0), -1)
        x = self.dropout(x)
        x = F.relu(self.fc1(x))
        x = self.dropout(x)
        logits = self.fc2(x)
        if return_probs:
            return F.softmax(logits, dim=1)
        return logits
