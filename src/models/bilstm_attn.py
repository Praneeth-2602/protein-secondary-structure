"""
CNN -> BiLSTM -> Attention hybrid.

The full model:
    1. 1D CNN extracts local motif features.
    2. Stacked bidirectional LSTM reads left-to-right and right-to-left,
       so residue `t` sees context on both sides (essential for beta sheets
       pairing across long distances).
    3. Attention weights which distant residues influence each prediction.

See docs/08-bilstm-attention.md.
"""

import torch
import torch.nn as nn


class CNNBiLSTMAttn(nn.Module):
    """
    CNN -> BiLSTM -> Attention hybrid for per-residue classification.

    Input : (B, embed_dim, L)  -- channels first (Conv1d format)
    Output: (B, num_classes, L) raw logits, plus attention weights (B, L)
    """

    def __init__(self, embed_dim: int, hidden_dim: int = 64, num_classes: int = 3):
        super().__init__()
        self.conv = nn.Conv1d(embed_dim, 32, kernel_size=3, padding=1)
        self.relu = nn.ReLU()
        self.bilstm = nn.LSTM(32, hidden_dim, batch_first=True, bidirectional=True)
        # Attention over positions (for visualization / analysis).
        self.attn_score = nn.Linear(hidden_dim * 2, 1)  # bidirectional doubles
        self.fc = nn.Linear(hidden_dim * 2, num_classes)

    def forward(self, x: torch.Tensor):
        # x: (B, embed_dim, L)
        x = self.relu(self.conv(x))  # (B, 32, L)
        x = x.transpose(1, 2)  # (B, L, 32) for LSTM
        out, _ = self.bilstm(x)  # (B, L, hidden_dim * 2)
        # Per-residue predictions.
        logits = self.fc(out)  # (B, L, num_classes)
        logits = logits.transpose(1, 2)  # (B, num_classes, L)
        # Attention weights for visualization.
        scores = self.attn_score(out)  # (B, L, 1)
        weights = torch.softmax(scores.squeeze(-1), dim=1)  # (B, L)
        return logits, weights
