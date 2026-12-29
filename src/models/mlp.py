"""
MLP baseline on a sliding window.

Predicts the secondary structure of the center residue from a fixed window
of surrounding residues using a small Multi-Layer Perceptron.

This is your baseline: quick to build, easy to understand. Every model after
this (CNN, RNN, BiLSTM) should beat it.

See docs/03-mlp-baseline.md.
"""

import torch
import torch.nn as nn


class MLPBaseline(nn.Module):
    """
    MLP that classifies each residue from a fixed window around it.

    Input : (B, L, embed_dim)  -- B = batch, L = window length
    Output: (B, 3)             -- raw logits for H / E / C
    """

    def __init__(self, window_size: int, embed_dim: int, hidden_dim: int = 64):
        super().__init__()
        input_dim = window_size * embed_dim
        self.network = nn.Sequential(
            nn.Flatten(),
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 3),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.network(x)
