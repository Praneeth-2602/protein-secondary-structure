"""
GRU (Gated Recurrent Unit) for protein secondary structure prediction.

A simpler gated recurrent unit than LSTM: merges cell state and hidden state
into one, and uses just two gates (reset + update). Trains faster and often
works as well as LSTM on smaller tasks.

See docs/07-gru.md.
"""

import torch
import torch.nn as nn


class GRUClassifier(nn.Module):
    """
    GRU-based classifier for per-residue secondary structure.

    Input : (B, L, embed_dim) with batch_first=True
    Output: (B, L, num_classes)
    """

    def __init__(self, embed_dim: int, hidden_dim: int = 64, num_classes: int = 3):
        super().__init__()
        self.gru = nn.GRU(embed_dim, hidden_dim, batch_first=True)
        self.fc = nn.Linear(hidden_dim, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.gru(x)  # (B, L, hidden_dim)
        out = self.fc(out)  # (B, L, num_classes)
        return out
