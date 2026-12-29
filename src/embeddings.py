"""
Embedding representations for amino acids.

Turns amino-acid integer IDs into vectors that a neural network can use.
Three strategies are provided: one-hot, learned, and ProtVec-style skip-gram.

See docs/02-embeddings.md for the beginner-friendly explanation.
"""

from typing import List

import numpy as np
import torch
import torch.nn as nn


def one_hot(seq: List[int], num_classes: int = 20) -> np.ndarray:
    """
    Convert a list of amino-acid IDs into a one-hot matrix of shape (L, 20).

    Each row is all zeros except a single 1 at the amino-acid's index.
    Downside: every amino acid is treated as equally different from every
    other amino acid.
    """
    L = len(seq)
    mat = np.zeros((L, num_classes), dtype=np.float32)
    for i, aa_id in enumerate(seq):
        if aa_id < num_classes:
            mat[i, aa_id] = 1.0
    return mat


class LearnedEmbedding(nn.Module):
    """
    A lookup table that turns amino-acid IDs into learned vectors.

    During training, PyTorch adjusts the vectors so that amino acids with
    similar roles end up with similar vectors. This is the standard approach
    in deep learning.
    """

    def __init__(self, num_embeddings: int = 22, embedding_dim: int = 8):
        super().__init__()
        self.embedding = nn.Embedding(num_embeddings, embedding_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x: (B, L) integer amino-acid IDs
        returns: (B, L, embedding_dim) vectors
        """
        return self.embedding(x)


def train_protvec(
    sequences: List[str], dim: int = 8, window: int = 3, epochs: int = 5
) -> np.ndarray:
    """
    Train a simplified skip-gram-style embedding (ProtVec) from sequences.

    This is a placeholder that returns a random matrix of shape (22, dim).
    Replace it with a real skip-gram training loop once you are comfortable
    with the basics (see docs/02-embeddings.md for references).
    """
    rng = np.random.RandomState(42)
    return rng.randn(22, dim).astype(np.float32)


def build_embedding(kind: str, num_embeddings: int = 22, dim: int = 8):
    """
    Return an embedding for the given kind: "one_hot", "learned", or "protvec".
    """
    if kind == "one_hot":
        return "one_hot"
    elif kind == "learned":
        return LearnedEmbedding(num_embeddings, dim)
    elif kind == "protvec":
        return train_protvec([], dim=dim)
    else:
        raise ValueError(f"Unknown embedding kind: {kind}")
