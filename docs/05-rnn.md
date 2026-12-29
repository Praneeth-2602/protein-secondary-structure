# 05 — Vanilla RNN (recurrence and memory, gentle)

## What it is, in plain English
So far, models look at a fixed window or local neighborhood. An **RNN** (Recurrent Neural Network) processes the sequence one residue at a time, carrying a **hidden state** `h` from one step to the next:

```
h_t = tanh( W_xh · x_t  +  W_hh · h_{t-1}  +  b )
y_t  = softmax( W_hy · h_t )
```

- `x_t` = embedding of residue `t`
- `h_{t-1}` = memory from all previous residues
- `h_t` = updated memory after seeing residue `t`
- `y_t` = prediction for residue `t`

So the prediction for residue `t` can depend on everything that came before it — the network has memory.

## Why it matters
It's the simplest sequence model with memory. You'll compare it to LSTM/GRU next to see why those were invented. The vanilla RNN tends to **forget** long-range context quickly (the "vanishing gradient" problem — we'll measure this in module 10), which motivates gated models.

## Expected deliverables (files to create)
Create `src/models/rnn.py`:
- `VanillaRNN(embed_dim, hidden_dim, num_classes=3)` — a PyTorch module using `torch.nn.RNN`:
  - `forward(x)` where `x` is `(B, L, embed_dim)` with `batch_first=True`
  - output `(B, L, num_classes)` — one prediction per residue

Create `check_rnn.py` (or notebook) that:
- Trains the vanilla RNN and prints train/val Q3 vs. MLP and CNN
- Prints per-class accuracy

## Beginner notes
- Set `batch_first=True` so your tensors stay `(B, L, C)` instead of PyTorch's default `(L, B, C)`.
- `nn.RNN` manages the hidden state automatically; you just read the output at every time step.
- Vanilla RNNs lose long-range context quickly — that's expected and normal here.

## References
- Dive into Deep Learning, "Recurrent Neural Networks": https://d2l.ai/chapter_recurrent-neural-networks/rnn.html
- PyTorch `nn.RNN`: https://pytorch.org/docs/stable/generated/torch.nn.RNN.html
- Andrej Karpathy, "The Unreasonable Effectiveness of Recurrent Neural Networks" (intuition, optional): https://karpathy.github.io/2015/05/21/rnn-effectiveness/
