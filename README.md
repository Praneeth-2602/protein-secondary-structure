# Protein Secondary Structure Prediction (Q3) + 3D Explorer

End-to-end deep learning pipeline and **interactive 3D visualization frontend** predicting per-residue protein secondary structure — **Helix (`H`) / Strand (`E`) / Coil (`C`)** — from raw amino-acid sequences.

Built following `plan.md` and `docs/00-overview.md` through `docs/10-regularization-and-experiments.md`.

---

## Highlights

- **From-scratch NumPy LSTM** (`src/models/lstm.py`): hand-written forward + BPTT passing central finite-difference gradient check at **`3.27e-11`** and matching PyTorch `nn.LSTMCell` at **`h=1.46e-08`, `c=3.74e-08`**.
- **6-model ladder** evaluated on identical splits across **Val**, **CB513 (513)**, **TS115 (115)**, and **CASP12 (21)** using **Q3 accuracy**, **SOV99 segment overlap**, per-class precision/recall/F1, and confusion matrices.
- **Full ablation suite**: MLP window size (`W=5..17`), regularization (`None` vs `Dropout 0.3 + WD 1e-4`), embeddings (`one-hot` vs `learned`), and vanishing-gradient analysis (`RNN` vs `LSTM` vs `GRU`).
- **Interactive 3D Protein Explorer** (`web/` + `serve.py`): zero-dependency HTML5 Canvas 3D ribbon viewer (orbit, zoom, pan, hover tooltip, click-to-inspect), Ground Truth / Predicted / Error Overlay / Attention Glow modes, aligned 1D sequence strip, interactive SVG benchmark dashboard, and **live custom-sequence 3D inference**.

---

## Results

### 1. Model Ladder (Raw Sequences — No PSSMs)

| Model | Params | Val Q3 | CB513 Q3 | CB513 SOV | TS115 Q3 | CASP12 Q3 | Train (s) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `VanillaRNN` | 7,171 | 57.3% | 56.9% | 44.5% | 58.2% | 56.2% | 5.9 |
| `LSTM` (unidirectional) | 25,987 | 58.1% | 56.7% | 44.1% | 59.2% | 58.8% | 19.6 |
| `GRU` (unidirectional) | 19,715 | 59.5% | 58.3% | 45.5% | 60.8% | 59.3% | 17.8 |
| `CNN1D` (dilated + 1×1) | 40,003 | 66.7% | 66.2% | 59.3% | 67.9% | 65.9% | 39.1 |
| `MLP` (window=13) | 27,587 | 67.3% | 67.0% | 58.9% | 68.6% | 66.0% | 37.0 |
| **`CNN-BiLSTM-Attn`** | **193,860** | **69.7%** | **68.7%** | **65.3%** | **71.2%** | **69.7%** | **127.6** |

*Key insight:* Unidirectional RNN/LSTM/GRU plateau around 57–59% because residue structure depends on **both** left and right neighbors. Combining 1D dilated convolutions with a bidirectional LSTM + attention jumps **+10.4 points Q3** and **+19.8 points SOV** over unidirectional GRU.

### 2. Window Size Ablation (`MLP`)

| Window | Best Val Q3 | Val Loss |
|---|---:|---:|
| `W=5` | 61.1% | 0.8558 |
| `W=9` | 65.2% | 0.7895 |
| `W=13` | 67.0% | 0.7576 |
| `W=17` | **67.6%** | **0.7472** |

### 3. Regularization & Embedding Ablations (`CNN-BiLSTM-Attn`)

- **Embeddings (val Q3):** `one-hot` `67.9%` vs **`learned` `68.8%`** (`+0.9%`).
- **Regularization (val loss):** `None` `0.6902` (`70.2%`) vs `Dropout 0.3 + WD 1e-4` `0.7065` (`69.3%`). *(With only 2,000 training proteins for 10 epochs, the heavier 0.3 dropout slightly underfit — strong evidence to tune dropout down to 0.1–0.2 or train longer.)*

### 4. From-Scratch NumPy LSTM Verification

- **Central finite-difference gradient check (`ε = 1e-6`):** overall max abs diff = **`3.27e-11`** (all 12 parameters `< 3.3e-11`).
- **PyTorch `nn.LSTMCell` forward parity:** `h` diff = **`1.46e-08`**, `c` diff = **`3.74e-08`**.

---

## Project Structure

```text
protein-secondary-structure/
├── data/                     # Train, Val, CB513, TS115, CASP12 CSVs
├── docs/                     # 00-overview.md .. 10-regularization-and-experiments.md
├── src/
│   ├── data.py               # Encoding, CSV loader, protein-level split, Dataset
│   ├── embeddings.py         # Embedding helpers
│   ├── evaluate.py           # Q3, SOV99, per-class metrics, confusion matrix
│   ├── geometry.py           # 3D Cα backbone generator from Q3 geometry
│   ├── train.py              # Masked CE loss & padded evaluation (fixed)
│   └── models/
│       ├── lstm.py           # From-scratch NumPy LSTM + BPTT + gradient check
│       ├── wrappers.py       # Unified PyTorch wrappers for all 6 models
│       └── mlp/cnn/rnn/gru/bilstm_attn.py
├── artifacts/models/         # Saved PyTorch checkpoints (.pt)
├── web/
│   ├── index.html            # 3-tab web app (3D Explorer, Benchmarks, Live Predictor)
│   ├── styles.css            # Dark biotech UI
│   ├── viewer3d.js           # Zero-dependency 3D ribbon renderer (Canvas)
│   ├── app.js                # State, synced sequence track, SVG charts
│   └── data/
│       ├── results.json      # Full metrics, ablations, vanishing-gradient & LSTM check
│       └── proteins.json     # 15 curated proteins (CB513/TS115/CASP12) with 3D coords
├── run_pipeline.py           # Full training, ablation, and export pipeline
└── serve.py                  # Stdlib HTTP server + POST /api/predict
```

---

## Quick Start

### Launch the 3D Explorer (with live custom-sequence prediction)

```bash
cd /Users/praneethpalugula/P-drive/Projects/ml/protein-secondary-structure
.venv/bin/python serve.py
```

Open **http://127.0.0.1:8080** in your browser.

- **3D Explorer:** Orbit/zoom/pan the 3D protein ribbon, toggle **Predicted / Ground Truth / Error Overlay / Attention Glow**, switch across all 6 models, and click any residue in 3D or in the aligned 1D sequence strip.
- **Benchmarks & Ablations:** Explore the model ladder chart, interactive H/E/C confusion matrix, vanishing-gradient curves, ablations, and NumPy LSTM verification.
- **Live Sequence Predictor:** Paste any amino-acid sequence (5–600 residues) to run live `CNN-BiLSTM-Attn` inference and open its predicted 3D fold immediately.

### Re-run the full ML pipeline

```bash
.venv/bin/python run_pipeline.py
```
