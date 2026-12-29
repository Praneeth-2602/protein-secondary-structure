"""
Vanilla RNN for protein secondary structure prediction.

Processes the sequence one residue at a time, carrying a hidden state from
one step to the next. Simplest sequence model with memory; used to
demonstrate why LSTM / GRU were invented (vanishing gradient on long
sequences).

See docs/05-rnn.md.
"""

import torch
import torch.nn as nn


class VanillaRNN(nn.Module):
    """
    Simple recurrent network for per-residue classification.

    Input : (B, L, embed_dim) with batch_first=True
    Output: (B, L, num_classes) -- one prediction per residue
    """

    def __init__(self, embed_dim: int, hidden_dim: int = 64, num_classes: int = 3):
        super().__init__()
        self.rnn = nn.RNN(embed_dim, hidden_dim, batch_first=True)
        self.fc = nn.Linear(hidden_dim, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, L, embed_dim)
        out, _ = self.rnn(x)  # out: (B, L, hidden_dim)
        out = self.fc(out)  # (B, L, num_classes)
        return out
