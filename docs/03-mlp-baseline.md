# 03 — MLP Baseline on a Sliding Window (your first neural network, gentle)

## What it is, in plain English
Instead of looking at one residue in isolation, we look at a **window** around it. For example, with window size 11, to predict residue `i` we feed the network the 5 residues before it, residue `i` itself, and the 5 residues after it.

We flatten all those residue vectors into one long vector and pass it through a small **MLP** (Multi-Layer Perceptron — a neural network with dense/fully-connected layers):
```
window embeddings → Flatten → Dense → ReLU → Dense → Softmax(3)
```
- **Dense / Linear layer**: every input connects to every output (like logistic regression but with many neurons).
- **ReLU**: replaces negative values with 0 (adds non-linearity).
- **Softmax(3)**: turns the final 3 scores into probabilities for H / E / C that add to 1.

This is your **baseline**: quick to build, easy to understand. Every model after this (CNN, RNN, BiLSTM) should beat it. If they don't, something is wrong.

## Why it matters
It uses only local context (within the window). It has no memory of anything outside the window. Everything we build later adds memory or broader context, so they should improve on this baseline.

## New terms (gentle definitions)
- **Epoch**: one complete pass through all training examples.
- **Batch**: instead of updating the model after every single example, we process a group (e.g. 32 examples) together, then update. Faster and more stable.
- **Learning rate**: how large a step the optimizer takes when adjusting weights. Too big = unstable; too small = slow.
- **Optimizer**: the algorithm that adjusts weights to reduce loss (we'll use `torch.optim.Adam`, a popular choice).
- **Cross-entropy loss**: for classification, measures the gap between predicted probabilities and true labels. Lower is better.

## Expected deliverables (files to create)
Create `src/models/mlp.py`:
- `MLPBaseline(window_size, embed_dim, hidden_dim)` — a PyTorch module:
  - `forward(x)` where `x` has shape `(B, L, embed_dim)` (B = batch size, L = window length)
    - flatten `x` to `(B, L * embed_dim)`
    - `Linear(L*embed_dim, hidden_dim)` → `ReLU` → `Linear(hidden_dim, 3)` → `LogSoftmax`
  - returns shape `(B, 3)` (log-probabilities for H/E/C per example in the batch)

Create `src/train.py`:
- `train_one_epoch(model, loader, optimizer, criterion)` → trains on all batches, returns average loss
- `evaluate(model, loader)` → returns average loss and Q3 accuracy (see module 09 for Q3)
- A simple training loop that runs for N epochs and prints train/val loss and Q3 each epoch

Create `check_mlp.py` (or notebook) that:
- Trains the MLP for a few epochs
- Prints train and validation Q3
- Prints per-class accuracy (H/E/C) and a confusion matrix

## Beginner notes
- `LogSoftmax` + `nn.NLLLoss` is PyTorch's standard, numerically-stable way to do multi-class classification. Think of it as the multi-class version of logistic regression's cross-entropy.
- Your inputs are `(B, L, embed_dim)` because each example is a window of `L` residues, each an `embed_dim`-vector.
- `hidden_dim` is a choice you make; 64 or 128 is fine to start.

## References
- Dive into Deep Learning, "Multilayer Perceptrons": https://d2l.ai/chapter_multilayer-perceptrons/mlp.html
- PyTorch `nn.Linear`, `nn.ReLU`, `nn.NLLLoss`: https://pytorch.org/docs/stable/nn.html
- PyTorch optimizers (Adam): https://pytorch.org/docs/stable/optim.html
- scikit-learn confusion matrix: https://scikit-learn.org/stable/modules/generated/sklearn.metrics.confusion_matrix.html
