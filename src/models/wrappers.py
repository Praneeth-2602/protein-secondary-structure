"""Unified per-residue PyTorch wrappers for the protein SS model ladder.

Every wrapper accepts integer token IDs ``x: (B, L)`` and returns logits
``(B, 3, L)`` (or ``(logits, attn_weights)`` for ``CNNBiLSTMAttnSeq``).
Supports both ``"learned"`` embeddings and fixed ``"onehot"`` encodings.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..data import NUM_AMINO_ACIDS, NUM_CLASSES, AA_TO_IDX


class ResidueEmbed(nn.Module):
    def __init__(self, embed_type: str = "learned", embed_dim: int = 32):
        super().__init__()
        self.embed_type = embed_type
        if embed_type == "onehot":
            self.embed_dim = NUM_AMINO_ACIDS
        else:
            self.embed_dim = embed_dim
            self.emb = nn.Embedding(NUM_AMINO_ACIDS, embed_dim, padding_idx=AA_TO_IDX["<PAD>"])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.embed_type == "onehot":
            return F.one_hot(x, num_classes=NUM_AMINO_ACIDS).float()
        return self.emb(x)


class MLPWindowSeq(nn.Module):
    """Sliding-window MLP baseline applied vectorially across every residue."""

    def __init__(self, window_size: int = 13, embed_dim: int = 32, hidden_dim: int = 64,
                 dropout: float = 0.0, embed_type: str = "learned"):
        super().__init__()
        assert window_size % 2 == 1, "window_size must be odd"
        self.embed = ResidueEmbed(embed_type, embed_dim)
        d = self.embed.embed_dim
        self.pad = window_size // 2
        self.conv_proj = nn.Conv1d(d, hidden_dim, kernel_size=window_size, padding=self.pad)
        self.drop = nn.Dropout(dropout)
        self.out = nn.Conv1d(hidden_dim, NUM_CLASSES, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.embed(x).transpose(1, 2)  # (B, D, L)
        h = F.relu(self.conv_proj(h))
        h = self.drop(h)
        return self.out(h)  # (B, 3, L)


class CNN1DSeq(nn.Module):
    """Dilated 1D CNN capturing local helix/sheet motifs + 1x1 mixing."""

    def __init__(self, embed_dim: int = 32, channels: int = 64, dropout: float = 0.2,
                 embed_type: str = "learned"):
        super().__init__()
        self.embed = ResidueEmbed(embed_type, embed_dim)
        d = self.embed.embed_dim
        self.net = nn.Sequential(
            nn.Conv1d(d, channels, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Conv1d(channels, channels, kernel_size=5, padding=2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Conv1d(channels, channels, kernel_size=3, dilation=2, padding=2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Conv1d(channels, NUM_CLASSES, kernel_size=1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(self.embed(x).transpose(1, 2))


class RNNSeq(nn.Module):
    def __init__(self, kind: str = "rnn", embed_dim: int = 32, hidden_dim: int = 64,
                 num_layers: int = 1, bidirectional: bool = False, dropout: float = 0.2,
                 embed_type: str = "learned"):
        super().__init__()
        self.embed = ResidueEmbed(embed_type, embed_dim)
        d = self.embed.embed_dim
        cls = {"rnn": nn.RNN, "lstm": nn.LSTM, "gru": nn.GRU}[kind]
        rnn_drop = dropout if num_layers > 1 else 0.0
        self.rnn = cls(d, hidden_dim, num_layers=num_layers, batch_first=True,
                       bidirectional=bidirectional, dropout=rnn_drop)
        self.drop = nn.Dropout(dropout)
        out_dim = hidden_dim * (2 if bidirectional else 1)
        self.fc = nn.Linear(out_dim, NUM_CLASSES)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.embed(x)
        out, _ = self.rnn(h)
        out = self.drop(out)
        return self.fc(out).transpose(1, 2)


class CNNBiLSTMAttnSeq(nn.Module):
    """Full hybrid: 1D CNN -> stacked BiLSTM -> additive attention -> classifier."""

    def __init__(self, embed_dim: int = 32, cnn_channels: int = 64, hidden_dim: int = 64,
                 num_layers: int = 2, dropout: float = 0.3, embed_type: str = "learned"):
        super().__init__()
        self.embed = ResidueEmbed(embed_type, embed_dim)
        d = self.embed.embed_dim
        self.conv1 = nn.Conv1d(d, cnn_channels, kernel_size=3, padding=1)
        self.conv2 = nn.Conv1d(cnn_channels, cnn_channels, kernel_size=5, padding=2)
        self.drop = nn.Dropout(dropout)
        self.bilstm = nn.LSTM(
            cnn_channels, hidden_dim, num_layers=num_layers, batch_first=True,
            bidirectional=True, dropout=(dropout if num_layers > 1 else 0.0),
        )
        self.attn_score = nn.Linear(hidden_dim * 2, 1)
        self.fc = nn.Linear(hidden_dim * 2, NUM_CLASSES)

    def forward(self, x: torch.Tensor):
        h = self.embed(x).transpose(1, 2)  # (B, D, L)
        h = F.relu(self.conv1(h))
        h = self.drop(h)
        h = F.relu(self.conv2(h))
        h = self.drop(h).transpose(1, 2)  # (B, L, C)
        out, _ = self.bilstm(h)
        out = self.drop(out)
        logits = self.fc(out).transpose(1, 2)  # (B, 3, L)
        scores = self.attn_score(out).squeeze(-1)  # (B, L)
        # Mask padding positions in attention softmax
        pad_mask = (x == AA_TO_IDX["<PAD>"])
        scores = scores.masked_fill(pad_mask, -1e9)
        attn = torch.softmax(scores, dim=1)
        return logits, attn
