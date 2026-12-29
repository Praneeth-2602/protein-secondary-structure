# 08 — CNN → BiLSTM → Attention (the full hybrid, gentle)

## What it is, in plain English
This is your best model, combining everything:
1. **1D CNN** extracts local motif features (e.g., helix periodicity).
2. **Stacked bidirectional LSTM** reads the sequence left-to-right **and** right-to-left, so residue `t` sees context on both sides. This matters because beta strands pair with distant residues.
3. **Attention** lets the model weight which distant residues influence each prediction — especially helpful for strand errors.

Architecture idea:
```
embed → Conv1d → BiLSTM(2 layers) → Attention → Linear → softmax(3) per position
```

## Why it matters
This combines every concept: convolution, bidirectional recurrence, and attention. It should give your highest Q3. It's also the model you'll analyze in module 10 (failure analysis + attention maps).

## New terms (gentle)
- **Bidirectional**: runs the LSTM forward (start→end) and backward (end→start), then concatenates. Each residue gets context from both directions. Hidden size doubles.
- **Attention weights**: a number per residue indicating how much the model "looks at" that residue when making a prediction. Softmax over positions makes them add to 1.

## Expected deliverables (files to create)
Create `src/models/bilstm_attn.py`:
- `CNNBiLSTMAttn(embed_dim, hidden_dim, num_classes=3)` — PyTorch module:
  - `forward(x)` → per-position output `(B, L, num_classes)`; also returns attention weights `(B, L)` for visualization

Create `check_bilstm_attn.py` (or notebook) that:
- Trains the hybrid and prints train/val Q3 vs. all previous models
- Visualizes attention weights for one sequence (heatmap over residue positions) and highlights a strand residue

## Beginner notes
- `nn.LSTM(..., bidirectional=True)` runs forward + backward; output hidden size is `2 * hidden_dim`.
- Keep attention simple: score each position with a small MLP, softmax over positions, take a weighted sum. You just need to *show* where the model looks.

## References
- Dive into Deep Learning, "Bidirectional Recurrent Neural Networks": https://d2l.ai/chapter_recurrent-modern/bidirectional-rnn.html
- Dive into Deep Learning, "Attention Mechanisms": https://d2l.ai/chapter_attention-mechanisms/
- PyTorch `nn.LSTM(bidirectional=True)`: https://pytorch.org/docs/stable/generated/torch.nn.LSTM.html
- "Attention Is All You Need" (Vaswani et al., 2017, optional): https://arxiv.org/abs/1706.03762
