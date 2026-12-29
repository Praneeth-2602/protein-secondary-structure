"""
1D CNN for protein secondary structure prediction.

Slides small filters across the sequence to detect local motifs (e.g. helix
periodicity ~3.6 residues) and predicts a label for every residue.

See docs/04-1d-cnn.md.
"""

import torch
import torch.nn as nn


class CNN1D(nn.Module):
    """
    1D convolutional network for per-residue classification.

    Input : (B, embed_dim, L)  -- PyTorch Conv1d expects channels first
    Output: (B, num_classes, L) -- one prediction per residue
    """

    def __init__(self, embed_dim: int, num_classes: int = 3):
        super().__init__()
        self.conv1 = nn.Conv1d(embed_dim, 32, kernel_size=3, padding=1)
        self.conv2 = nn.Conv1d(32, 64, kernel_size=3, dilation=2, padding=2)
        self.conv3 = nn.Conv1d(64, num_classes, kernel_size=1)  # pointwise mix
        self.relu = nn.ReLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, embed_dim, L) already in channels-first layout
        x = self.relu(self.conv1(x))
        x = self.relu(self.conv2(x))
        x = self.conv3(x)  # (B, num_classes, L)
        return x
