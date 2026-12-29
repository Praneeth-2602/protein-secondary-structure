# 10 — Regularization & Experiments (overfitting, ablations, gentle)

## What it is, in plain English
Your training sets are small compared to model capacity, so **overfitting** is real: the model memorizes training data but fails on new proteins. You'll diagnose and fix this:

1. **Regularization ablation**: train your best model with/without **dropout** (randomly zeroing some activations during training), with/without **L2 weight decay** (penalizing large weights), and with **early stopping** (stop when validation stops improving). Plot train vs. validation gap for each.
2. **Window size vs. accuracy** (MLP/CNN): how much context does the model need before accuracy plateaus?
3. **Vanishing gradient**: measure gradient size across long proteins for vanilla RNN vs. LSTM vs. GRU. LSTM/GRU should decay much more slowly.
4. **Failure analysis**: per-class confusion + attention maps on strand residues — show where the model still struggles.
5. **Reference ceiling (optional)**: use a pretrained protein language model (e.g., ESM) embeddings as features; compare your from-scratch model to it. State clearly this is a reference, not your contribution. Skip if too heavy.

## Why it matters
This turns your project from "a model that runs" into "an experiment with conclusions." It applies Module 2 (overfitting) and Module 5 (attention/bidirectional) seriously.

## Expected deliverables (files to create)
Update `src/train.py`:
- `train_with_early_stopping(...)` → returns best model + history (train/val loss per epoch)

Your models should accept a `dropout` argument; pass `weight_decay` to the optimizer (`torch.optim.Adam(..., weight_decay=1e-4)`).

Create `experiments.ipynb` or `run_experiments.py` that:
- Plots train vs. validation loss/accuracy across epochs (shows overfitting)
- Compares dropout on/off, L2 on/off
- Plots window size vs. Q3 for the MLP/CNN
- Plots gradient norm vs. sequence position/depth for RNN vs. LSTM vs. GRU
- Prints attention heatmap on a strand-containing sequence and notes what the model attends to
- (Optional) Loads ESM embeddings and reports Q3 with ESM features as the ceiling

## Beginner notes
- **Dropout**: during training only (`model.train()`), randomly zeroes some activations to prevent co-adaptation. During evaluation (`model.eval()`), dropout is off.
- **L2 weight decay**: `torch.optim.Adam(model.parameters(), weight_decay=1e-4)` penalizes large weights.
- **Early stopping**: stop when validation loss hasn't improved for N epochs; restore the best weights.
- **Gradient norm vs. position**: for long sequences, vanilla RNN gradients shrink toward zero (vanishing gradient); LSTM/GRU gradients stay healthier.

## References
- Dive into Deep Learning, "Dropout": https://d2l.ai/chapter_optimization/dropout.html
- Dive into Deep Learning, "Weight Decay": https://d2l.ai/chapter_optimization/weight-decay.html
- Early stopping: general ML concept; PyTorch training-loop tutorials show how to implement it
- ESM (Meta protein language model, optional): https://github.com/facebookresearch/esm (only if you have time/compute)
- CB513 / TS115 / CASP12: standard benchmarks to cite in your report
