# Protein Secondary Structure Prediction — Implementation Plan

**Task:** Given an amino-acid sequence (e.g. `MKTAYIAKQR...`), predict per-residue secondary structure: **helix / strand / coil** (Q3).

**Home:** `ml/protein-secondary-structure/`

**Target runtime:** ~8 weeks, Colab GPU. Sequences are short (a few hundred residues), so compute is light.

---

## 1. Why this fits the syllabus

Unlike toy NLP examples, the course modules map directly onto the standard solution:

| Syllabus item | Where it applies |
|---|---|
| Stacked bidirectional LSTM/GRU (Module 4–5) | Residue structure depends on neighbors on both sides → BiLSTM core |
| 1D dilated convolutions (Module 3–5) | Capture local motifs (helix periodicity ~3.6 residues); dilation widens context cheaply; 1×1 conv mixes per-residue features |
| Skip-gram with negative sampling (Module 4) | ProtVec: word2vec over overlapping 3-mers of amino acids → real embedding use-case |
| Attention | Show which distant residues influence a prediction (beta-sheet pairing across long range) |
| Overfitting (Module 2) | Training sets are small relative to model capacity |

---

## 2. Data plan

Standard benchmarks:
- **CB513**, **TS115**, **CASP12** test sets
- Training data from PDB-derived sets; **ProteinNet** is a common packaged option

**Before committing:** confirm which of CB513 / TS115 / CASP12 / ProteinNet is currently downloadable and how large each is.

**Expectations to set:** raw-sequence models land lower than models fed evolutionary profiles (PSSMs), which are expensive to compute. Do not promise a number; report what you get, with one-hot as your floor.

---

## 3. Model ladder (same data, same splits)

Build incrementally and compare on identical train/val/test splits:

1. **MLP on sliding window** (baseline)
2. **1D CNN** (dilated convs + 1×1 feature mixing)
3. **Vanilla RNN**
4. **LSTM**
5. **GRU**
6. **CNN → BiLSTM → attention** (final hybrid)

**Embedding comparison (applied across the ladder):**
- One-hot
- Learned embeddings
- From-scratch skip-gram on 3-mers (ProtVec) — Module 4

---

## 4. From-scratch NumPy LSTM (core scope item)

Build **one** from-scratch NumPy LSTM:
- Hand-written forward + BPTT
- Numerical gradient check
- Match against a PyTorch LSTM implementation

Keep this to a single model — it's the main scope risk.

---

## 5. Evaluation

**Primary:** per-residue **Q3 accuracy** (helix / strand / coil).

**Optional stretch:** segment-level overlap (**SOV**).

Report per-class confusion too — strands are usually the hardest class (long-range pairing).

---

## 6. Experiments (report material)

1. **Window size vs. accuracy** — how much context the problem needs; why shallow models plateau.
2. **Vanishing gradient** — measured across long proteins for RNN vs. LSTM vs. GRU.
3. **Failure analysis** — per-class confusion + attention maps on strand errors (long-range beta-sheet pairing).
4. **Regularization ablation** — dropout, L2, early stopping vs. train/validation gap.
5. **Reference ceiling** — pretrained protein language model (e.g. ESM) embeddings as input features; explicit that this is a reference point, not your contribution.

---

## 7. 8-week schedule

| Weeks | Work |
|---|---|
| 1–2 | Data pipeline, MLP and CNN baselines, Q3 evaluation |
| 3–4 | From-scratch LSTM with gradient check, RNN/LSTM/GRU comparison |
| 5–6 | Skip-gram embeddings, CNN-BiLSTM-attention hybrid, regularization ablations |
| 7–8 | Error analysis, attention visualization, report |

---

## 8. Scope guardrails

- **If time gets tight:** drop the skip-gram or the GRU.
- **Never drop:** the gradient-checked from-scratch LSTM and the regularization ablations.

---

## 9. Deliverables

- Data loading + train/val/test split script
- Model implementations (NumPy from-scratch LSTM + PyTorch ladder)
- Embedding variants (one-hot / learned / ProtVec skip-gram)
- Evaluation harness (Q3 [+ SOV], per-class confusion)
- Experiment results (window size, vanishing gradient, regularization ablation, failure analysis, ESM reference ceiling)
- Final report

---

## 10. Notes

- Runs on a Colab GPU; nothing here is heavy.
- The gradient-checked NumPy LSTM is the highest-risk item — start it early (Week 3).
