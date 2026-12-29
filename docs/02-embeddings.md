# 02 — Embeddings (turning amino acids into numbers, no DL knowledge assumed)

## What it is, in plain English
A neural network works with **vectors** (lists of numbers), not letters. You need to convert each amino acid into a vector. We'll try three ways:

1. **One-hot encoding.** A 20-dimensional vector of all zeros, except a single `1` at the amino acid's position. For example, `A` → `[1,0,0,...,0]`, `R` → `[0,1,0,...,0]`. Downside: every amino acid is equally different from every other; the network learns nothing about similarity between amino acids.

2. **Learned embedding.** A lookup table (a matrix) with one row per amino acid. Row `i` is a vector of, say, 8 numbers. The network adjusts these numbers during training, so amino acids that play similar roles end up with similar vectors. This is the standard approach in deep learning.

3. **ProtVec / skip-gram (optional, from-scratch).** Inspired by how word2vec turns words into vectors, we train on overlapping 3-mers (e.g. `MKT`, `KTA`, `TAY`) so that amino acids appearing in similar contexts get similar vectors. We train this separately in NumPy, then use the vectors as fixed features.

## Why it matters
One-hot is your "floor" baseline. Learned embeddings almost always beat one-hot because the network discovers which amino acids are functionally similar. ProtVec shows how an NLP idea transfers to proteins.

## Expected deliverables (files to create)
Create `src/embeddings.py` with:
- `one_hot(seq)` → a NumPy array of shape `(L, 20)` where `L` is sequence length
- `LearnedEmbedding(torch.nn.Module)` — a tiny PyTorch module wrapping `torch.nn.Embedding(21, d)` where `d` is the embedding size (e.g. 8). It takes integer amino-acid IDs and returns their vectors.
- `train_protvec(sequences, dim=8, window=3, epochs=5)` → a NumPy matrix of shape `(21, 8)` (from-scratch skip-gram with negative sampling; keep it simple — a working version is enough)
- `build_embedding(kind, dim=8)` → returns the embedding matrix for one of: `"one_hot"`, `"learned"`, `"protvec"`

Create a notebook/script `check_embeddings.py` that:
- Encodes a short sequence (e.g. `MKTAY`) three ways and prints each resulting array shape
- For ProtVec: prints which amino acids are "nearest" to each other (so you can see if, say, hydrophobic residues cluster)

## Beginner notes
- `torch.nn.Embedding(num_embeddings, embedding_dim)` is just a table: `embedding[3]` returns row 3 (a vector). During training, PyTorch updates those rows automatically.
- Embedding dimension `d` is a choice you make; 8 or 16 is plenty to start.
- Shape `(L, 20)` means `L` rows (one per residue) and 20 columns (one per amino acid).

## References
- Dive into Deep Learning, "Word Embedding with word2vec" (skip-gram + negative sampling; mentally replace "word" with "amino-acid 3-mer"): https://d2l.ai/chapter_natural-language-processing/word2vec.html
- PyTorch `nn.Embedding`: https://pytorch.org/docs/stable/generated/torch.nn.Embedding.html
- ProtVec paper (optional, just to see the idea): https://www.nature.com/articles/s41598-017-06849-7
