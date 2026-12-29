# 00 — Project Overview & Setup (no deep-learning background assumed)

## The problem in plain English
A protein is a chain of smaller building blocks called **amino acids** (represented by letters like `M`, `K`, `T`, `A`, ...). Each amino acid in the chain folds into one of three local shapes:
- **H**elix — a spiral
- **E**strand — a flat sheet segment
- **C**oil — everything else (loops, turns)

Your job: given the sequence of letters, predict H / E / C for **every single position** in the chain. This is called **Q3 protein secondary-structure prediction**.

## What "deep learning" means here
You already know traditional ML: logistic regression, decision trees, random forests, maybe a small neural network with one hidden layer.

Deep learning = neural networks with **many layers** that learn representations automatically from raw data. Instead of you hand-engineering features (like "is this residue hydrophobic?"), the network learns useful patterns from the sequence itself.

## New terms you'll meet (and where they're defined)
| Term | Simple meaning | Defined in |
|---|---|---|
| Tensor | A multi-dimensional array of numbers (like a NumPy array with extra axes) | 01 |
| Epoch | One full pass through the training data | 03 |
| Batch | A small group of examples processed together | 03 |
| Learning rate | How big a step the optimizer takes at each update | 03 |
| Activation / ReLU | A function that adds non-linearity (ReLU = "negative becomes zero") | 03 |
| Softmax | Turns scores into probabilities that add to 1 | 03 |
| Cross-entropy loss | Measures how far predicted probabilities are from true labels | 03 |
| Embedding | A lookup table that turns each amino acid into a vector of numbers | 02 |
| Convolution / filter | A small pattern that slides across the sequence to detect local motifs | 04 |
| Hidden state | Memory carried from one residue to the next | 05 |
| Gate | A "valve" that decides what information to keep or discard | 06 |
| Attention | Lets the model focus on relevant distant residues | 08 |

## Prerequisites to install
You need Python and these libraries:

```bash
pip install numpy pandas matplotlib scikit-learn torch biopython
```

- `numpy`, `pandas`: data handling (you probably know these)
- `matplotlib`: plotting graphs
- `scikit-learn`: metrics like confusion matrix (you probably know this)
- `torch`: PyTorch, the deep-learning library we use (new to you — we'll introduce it gradually)
- `biopython`: helpful for reading protein sequence files (optional but useful)

## Suggested folder layout
```
protein-secondary-structure/
├── plan.md             # 8-week roadmap
├── docs/               # this folder: one gentle file per module
├── data/               # raw + processed datasets (do not commit large files)
├── notebooks/          # your scratch work (optional)
└── src/                # final clean code
    ├── data.py
    ├── embeddings.py
    ├── models/
    │   ├── mlp.py
    │   ├── cnn.py
    │   ├── rnn.py
    │   ├── lstm.py       # from-scratch NumPy LSTM
    │   ├── gru.py
    │   └── bilstm_attn.py
    ├── train.py
    └── evaluate.py
```

## How to use these docs
Work through `00 → 01 → ... → 10` in order. Each file is one module:
1. **What it is** — explained with no assumed DL knowledge.
2. **Why it matters** — the intuition.
3. **Expected deliverables** — the exact files/functions to write.
4. **A tiny "run this" check** — a script/notebook you can execute to confirm the module works.
5. **References** — gentle tutorials to read if you get stuck.

**Rule:** Do not move to the next module until the current module's check runs and you can explain it out loud.

## Success check at the end
- A pipeline that loads a protein dataset, encodes sequences, trains several models, and prints Q3 accuracy.
- A from-scratch LSTM whose gradients match PyTorch (we'll verify with a gradient check).
- A 1–2 page report with Q3, per-class accuracy, and an attention map.
