# 07 — GRU (a simpler gated recurrent unit, gentle)

## What it is, in plain English
A **GRU** (Gated Recurrent Unit) is like a streamlined LSTM. It merges the cell state and hidden state into one and uses just **two gates**:
- **Reset gate**: decides how much past memory to forget.
- **Update gate**: decides how much new information to add vs. how much old memory to keep.

It trains faster and has fewer parameters than LSTM, often working just as well on smaller tasks.

Architecture idea:
```
embed → GRU(hidden_dim) → Linear → softmax(3)   (one prediction per residue)
```

## Why it matters
Compare RNN → LSTM → GRU:
- Vanilla RNN: forgets long context quickly.
- LSTM: remembers long context well, but more complex.
- GRU: simpler and faster, often matches LSTM on smaller problems.

On your short protein sequences, GRU may match LSTM with fewer parameters.

## Expected deliverables (files to create)
Create `src/models/gru.py`:
- `GRUClassifier(embed_dim, hidden_dim, num_classes=3)` — a PyTorch module using `torch.nn.GRU` (`batch_first=True`):
  - `forward(x)` → per-position output `(B, L, num_classes)`

Create `check_gru.py` (or notebook) that:
- Trains GRU and prints train/val Q3 vs. vanilla RNN and LSTM
- Prints per-class accuracy and notes whether GRU matches LSTM on your data

## Beginner notes
- Like `nn.RNN` and `nn.LSTM`, use `batch_first=True`.
- GRU has no separate cell state; `h_t` carries everything. That's the main conceptual difference from LSTM.

## References
- Dive into Deep Learning, "Gated Recurrent Unit (GRU)": https://d2l.ai/chapter_recurrent-modern/gru.html
- PyTorch `nn.GRU`: https://pytorch.org/docs/stable/generated/torch.nn.GRU.html
- Original GRU paper (Cho et al., 2014, optional): https://arxiv.org/abs/1406.1078
