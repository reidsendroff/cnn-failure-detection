"""Four-block convolutional classifier for CIFAR-10."""

import torch
from torch import nn


class myCNN(nn.Module):
    """Map RGB images [B, 3, 32, 32] to unnormalized class logits [B, 10]."""

    def __init__(self, num_classes: int = 10):
        super().__init__()
        self.convolution = nn.Sequential(
            nn.Conv2d(3, 16, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(16, 32, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128 * 2 * 2, 256),
            nn.ReLU(),
            nn.Linear(256, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 4 or x.shape[1:] != (3, 32, 32):
            raise ValueError("Expected a batch of RGB images with shape [B, 3, 32, 32]")
        return self.classifier(self.convolution(x))
