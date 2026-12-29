# 04 — 1D CNN (convolutions on sequences, gentle)

## What it is, in plain English
The MLP looks at a fixed window and treats all positions inside it somewhat equally. A **1D convolution** (Conv1d) slides a small **filter** (also called a kernel) across the sequence, looking at a tiny local neighborhood at each position.

Think of it like a magnifying glass moving along the protein chain. At each spot, the filter detects a local pattern (e.g., "this short stretch looks like part of a helix"). Because the same filter is applied at every position, the network learns to recognize that motif wherever it appears.

**Dilated convolution**: the filter skips positions (e.g., looks at every 2nd residue). This widens the field of view without adding parameters — useful for catching patterns like helix periodicity (~3.6 residues) or longer-range context cheaply.

Architecture idea:
```
embed → Conv1d(kernel=3) → ReLU → Conv1d(kernel=3, dilation=2) → ReLU → Conv1d(kernel=1) → Softmax per position
```
The final `kernel=1` conv just mixes the features at each position (like a tiny dense layer applied independently everywhere).

## Why it matters
This teaches you convolutions on sequences — the direct cousin of image convolutions, but along one axis (the sequence). You learn:
- **Receptive field**: how many input residues influence one output position.
- **Padding**: adding dummy values at the ends so the output length equals the input length (you still predict every residue).
- **Dilation**: widening context cheaply.

## Expected deliverables (files to create)
Create `src/models/cnn.py`:
- `CNN1D(embed_dim, num_classes=3)` — a PyTorch module:
  - two dilated `Conv1d` layers + one `kernel=1` pointwise `Conv1d`, each followed by `ReLU`
  - `forward(x)` where `x` is `(B, embed_dim, L)` → output `(B, num_classes, L)` (one prediction per residue)

Create `check_cnn.py` (or notebook) that:
- Trains the CNN and prints train/val Q3 vs. the MLP baseline
- Prints the receptive field (how many input residues influence one output)

## Beginner notes
- PyTorch `Conv1d` expects input `(B, C, L)` (batch, channels, length). Your embeddings are `(B, L, C)`, so use `.transpose(1, 2)` before the conv and `.transpose(1, 2)` back after.
- Use `padding='same'` so the sequence length doesn't shrink after each conv layer (you need to predict every residue).
- A `kernel=1` convolution is just a dense layer applied independently at each position — it mixes the channels/features.

## References
- Dive into Deep Learning, "Convolutional Neural Networks" (focus on 1D intuition): https://d2l.ai/chapter_convolutional-neural-networks/
- PyTorch `nn.Conv1d`: https://pytorch.org/docs/stable/generated/torch.nn.Conv1d.html
- CS231n CNN notes (read receptive field / padding parts): https://cs231n.github.io/convolutional-networks/
- Dilated convolution visual guide: https://github.com/vdumoulin/conv_arithmetic
