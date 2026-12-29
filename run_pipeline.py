"""End-to-end training, evaluation, ablation, and 3D data export pipeline.

Follows plan.md and docs/00-overview.md through docs/10-regularization-and-experiments.md:
  1. From-scratch NumPy LSTM numerical gradient check + PyTorch parity check
  2. Model ladder (MLP, CNN1D, VanillaRNN, LSTM, GRU, CNN-BiLSTM-Attn)
     evaluated on Val, CB513 (513), TS115 (115), and CASP12 (21)
  3. Window-size ablation (MLP: W = 5, 9, 13, 17)
  4. Regularization ablation (CNN-BiLSTM-Attn: none vs dropout=0.3 + wd=1e-4)
  5. Embedding ablation (CNN-BiLSTM-Attn: one-hot vs learned)
  6. Vanishing-gradient experiment (RNN vs LSTM vs GRU across lengths 10..150)
  7. Exports checkpoints (artifacts/models/) and web frontend JSONs (web/data/)
"""

from __future__ import annotations

import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from src.data import (
    load_cb513,
    ProteinSSDataset,
    IDX_TO_LABEL,
)
from src.evaluate import (
    q3_accuracy,
    per_class_accuracy,
    per_class_metrics,
    confusion_matrix,
    sov_score_sequence,
)
from src.geometry import generate_3d_backbone
from src.models.lstm import LSTMCell, numerical_gradient_check
from src.models.wrappers import (
    MLPWindowSeq,
    CNN1DSeq,
    RNNSeq,
    CNNBiLSTMAttnSeq,
)
from src.train import forward_model, masked_cross_entropy


def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def run_numpy_lstm_checks() -> dict:
    """Numerical gradient check + PyTorch nn.LSTMCell forward parity."""
    rng = np.random.RandomState(42)
    cell = LSTMCell(4, 3)
    x_t = rng.randn(4, 1)
    h_prev = rng.randn(3, 1)
    c_prev = rng.randn(3, 1)
    target = rng.randn(3, 1)

    def loss_fn(c):
        return float(0.5 * np.sum((c.cache["h_t"] - target) ** 2))

    cell.forward(x_t, h_prev, c_prev)
    dh = cell.cache["h_t"] - target
    dc = np.zeros_like(c_prev)
    cell.zero_grads()
    max_diff = numerical_gradient_check(cell, x_t, h_prev, c_prev, loss_fn, dh_next=dh, dc_next=dc)
    per_param = {k: float(np.max(np.abs(v))) for k, v in cell.grads.items()}

    # Parity check against PyTorch nn.LSTMCell
    pt = nn.LSTMCell(4, 3)
    with torch.no_grad():
        # PyTorch gate order: i, f, g, o
        pt.weight_ih.copy_(torch.tensor(np.vstack([cell.W_i, cell.W_f, cell.W_c, cell.W_o]), dtype=torch.float32))
        pt.weight_hh.copy_(torch.tensor(np.vstack([cell.U_i, cell.U_f, cell.U_c, cell.U_o]), dtype=torch.float32))
        pt.bias_ih.copy_(torch.tensor(np.vstack([cell.b_i, cell.b_f, cell.b_c, cell.b_o]).ravel(), dtype=torch.float32))
        pt.bias_hh.zero_()
        h_np, c_np = cell.forward(x_t, h_prev, c_prev)
        h_pt, c_pt = pt(
            torch.tensor(x_t.T, dtype=torch.float32),
            (torch.tensor(h_prev.T, dtype=torch.float32), torch.tensor(c_prev.T, dtype=torch.float32)),
        )
        parity_h = float(np.max(np.abs(h_np.T - h_pt.numpy())))
        parity_c = float(np.max(np.abs(c_np.T - c_pt.numpy())))

    return {
        "max_abs_grad_diff": max_diff,
        "passed": bool(max_diff < 1e-6),
        "pytorch_parity_h": parity_h,
        "pytorch_parity_c": parity_c,
        "param_grad_norms": {k: round(v, 5) for k, v in per_param.items()},
    }


def eval_full(model, loader, criterion, device="cpu") -> dict:
    model.eval()
    total_loss, n_batches = 0.0, 0
    all_t, all_p = [], []
    sovs = []
    with torch.no_grad():
        for xb, yb, mb in loader:
            xb, yb, mb = xb.to(device), yb.to(device), mb.to(device)
            logits, _ = forward_model(model, xb)
            loss = masked_cross_entropy(logits, yb, mb, criterion)
            total_loss += loss.item()
            n_batches += 1
            preds = logits.argmax(dim=1)
            for i in range(xb.shape[0]):
                valid = mb[i].bool().cpu().numpy()
                yt = yb[i].cpu().numpy()[valid]
                yp = preds[i].cpu().numpy()[valid]
                all_t.append(yt)
                all_p.append(yp)
                sovs.append(sov_score_sequence(yt, yp))
    yt_all = np.concatenate(all_t)
    yp_all = np.concatenate(all_p)
    return {
        "loss": round(total_loss / max(n_batches, 1), 4),
        "q3": round(q3_accuracy(yt_all, yp_all), 4),
        "sov": round(float(np.mean(sovs)), 4),
        "per_class_acc": {k: round(v, 4) for k, v in per_class_accuracy(yt_all, yp_all).items()},
        "per_class": per_class_metrics(yt_all, yp_all),
        "confusion": confusion_matrix(yt_all, yp_all).tolist(),
        "n_residues": int(len(yt_all)),
    }


def train_model(name, model, tr_loader, va_loader, epochs=8, lr=2e-3, wd=1e-4, device="cpu"):
    t0 = time.time()
    model = model.to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=wd)
    crit = nn.CrossEntropyLoss(reduction="none")
    best_loss = float("inf")
    best_state = None
    history = []

    for ep in range(1, epochs + 1):
        model.train()
        tr_sum, nb = 0.0, 0
        for xb, yb, mb in tr_loader:
            xb, yb, mb = xb.to(device), yb.to(device), mb.to(device)
            opt.zero_grad()
            logits, _ = forward_model(model, xb)
            loss = masked_cross_entropy(logits, yb, mb, crit)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tr_sum += loss.item()
            nb += 1
        tr_loss = tr_sum / max(nb, 1)
        va_res = eval_full(model, va_loader, crit, device)
        history.append({
            "epoch": ep,
            "train_loss": round(tr_loss, 4),
            "val_loss": va_res["loss"],
            "val_q3": va_res["q3"],
            "val_sov": va_res["sov"],
        })
        if va_res["loss"] < best_loss:
            best_loss = va_res["loss"]
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)
    dt = round(time.time() - t0, 2)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(
        f"[{name:24s}] params={n_params:7d} best_val_q3={max(h['val_q3'] for h in history):.4f} "
        f"final_val_loss={best_loss:.4f} time={dt:.1f}s"
    )
    return model, history, n_params, dt


def vanishing_gradient_experiment() -> dict:
    """Measure ||dL/dh_0|| / ||dL/dh_T|| across sequence lengths for RNN/LSTM/GRU."""
    set_seed(0)
    lengths = [10, 25, 50, 100, 150]
    results = {}
    for kind, cls in [("RNN", nn.RNN), ("LSTM", nn.LSTM), ("GRU", nn.GRU)]:
        ratios = []
        for L in lengths:
            model = cls(16, 32, batch_first=True)
            x = torch.randn(4, L, 16, requires_grad=False)
            h0 = torch.zeros(1, 4, 32, requires_grad=True)
            if kind == "LSTM":
                c0 = torch.zeros(1, 4, 32, requires_grad=True)
                out, _ = model(x, (h0, c0))
            else:
                out, _ = model(x, h0)
            loss = out[:, -1, :].pow(2).sum()
            loss.backward()
            g0 = float(h0.grad.norm().item())
            # Approximate gradient at last step via output norm
            gT = float((2.0 * out[:, -1, :]).norm().item()) + 1e-12
            ratios.append(round(g0 / gT, 6))
        results[kind] = ratios
    return {"lengths": lengths, "ratios": results}


def pick_curated_proteins(datasets: dict[str, list[tuple[str, str]]]) -> list[dict]:
    """Select 15 diverse, well-proportioned proteins across CB513/TS115/CASP12."""
    picks = []
    for ds_name, prots in datasets.items():
        # Filter to clean lengths 55..220 containing H, E, and C for visually rich 3D folds
        cands = [
            (i, s, y) for i, (s, y) in enumerate(prots)
            if 60 <= len(s) <= 210 and ("H" in y and "E" in y and "C" in y)
        ]
        # Prefer varied helix/sheet ratios
        cands.sort(key=lambda t: abs(t[2].count("H") / len(t[2]) - 0.35))
        step = max(len(cands) // 5, 1)
        chosen = cands[::step][:5]
        for rank, (orig_i, seq, sst3) in enumerate(chosen, 1):
            picks.append({
                "id": f"{ds_name.lower()}_{rank:02d}",
                "name": f"{ds_name} #{orig_i + 1}",
                "dataset": ds_name,
                "length": len(seq),
                "seq": seq,
                "true_q3": sst3,
            })
    return picks


def main():
    set_seed(42)
    artifacts_dir = ROOT / "artifacts" / "models"
    web_data_dir = ROOT / "web" / "data"
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    web_data_dir.mkdir(parents=True, exist_ok=True)

    print("=== 1. From-scratch NumPy LSTM Gradient Check & Parity ===")
    lstm_check = run_numpy_lstm_checks()
    print(f"Parity h={lstm_check['pytorch_parity_h']:.2e} c={lstm_check['pytorch_parity_c']:.2e}")

    print("\n=== 2. Loading Datasets ===")
    train_all = load_cb513(str(ROOT / "data" / "training_secondary_structure_train.csv"))
    val_all = load_cb513(str(ROOT / "data" / "validation_secondary_structure_valid.csv"))
    cb513 = load_cb513(str(ROOT / "data" / "test_secondary_structure_cb513.csv"))
    ts115 = load_cb513(str(ROOT / "data" / "test_secondary_structure_ts115.csv"))
    casp12 = load_cb513(str(ROOT / "data" / "test_secondary_structure_casp12.csv"))

    # Use clean reproducible subset for fast CPU training; FULL benchmark test sets!
    rng = random.Random(42)
    train_sub = rng.sample(train_all, min(2000, len(train_all)))
    val_sub = rng.sample(val_all, min(400, len(val_all)))
    max_len = 384
    bs = 32

    tr_loader = DataLoader(ProteinSSDataset(train_sub, max_len=max_len), batch_size=bs, shuffle=True)
    va_loader = DataLoader(ProteinSSDataset(val_sub, max_len=max_len), batch_size=bs)
    test_loaders = {
        "Val": va_loader,
        "CB513": DataLoader(ProteinSSDataset(cb513, max_len=max_len), batch_size=bs),
        "TS115": DataLoader(ProteinSSDataset(ts115, max_len=max_len), batch_size=bs),
        "CASP12": DataLoader(ProteinSSDataset(casp12, max_len=max_len), batch_size=bs),
    }
    crit = nn.CrossEntropyLoss(reduction="none")

    print("\n=== 3. Training Model Ladder ===")
    ladder_specs = [
        ("MLP", lambda: MLPWindowSeq(window_size=13, embed_dim=32, hidden_dim=64, dropout=0.1), 8, 3e-3, 1e-4),
        ("CNN1D", lambda: CNN1DSeq(embed_dim=32, channels=64, dropout=0.2), 10, 2.5e-3, 1e-4),
        ("VanillaRNN", lambda: RNNSeq("rnn", embed_dim=32, hidden_dim=64, dropout=0.2), 8, 2.5e-3, 1e-4),
        ("LSTM", lambda: RNNSeq("lstm", embed_dim=32, hidden_dim=64, dropout=0.2), 10, 2.5e-3, 1e-4),
        ("GRU", lambda: RNNSeq("gru", embed_dim=32, hidden_dim=64, dropout=0.2), 10, 2.5e-3, 1e-4),
        ("CNN-BiLSTM-Attn", lambda: CNNBiLSTMAttnSeq(embed_dim=32, cnn_channels=64, hidden_dim=64, num_layers=2, dropout=0.3), 12, 2e-3, 1e-4),
    ]

    trained_models = {}
    ladder_results = {}
    for name, fac, ep, lr, wd in ladder_specs:
        set_seed(42)
        m, hist, n_params, dt = train_model(name, fac(), tr_loader, va_loader, epochs=ep, lr=lr, wd=wd)
        trained_models[name] = m
        evals = {ds: eval_full(m, ld, crit) for ds, ld in test_loaders.items()}
        ladder_results[name] = {
            "params": n_params,
            "train_time_s": dt,
            "history": hist,
            "metrics": evals,
        }
        torch.save(m.state_dict(), artifacts_dir / f"{name.lower().replace('-', '_')}.pt")
        print(
            f"    -> CB513 Q3={evals['CB513']['q3']:.4f} SOV={evals['CB513']['sov']:.4f} | "
            f"TS115 Q3={evals['TS115']['q3']:.4f} | CASP12 Q3={evals['CASP12']['q3']:.4f}"
        )

    print("\n=== 4. Window Size Ablation (MLP) ===")
    window_ablation = []
    for w in [5, 9, 13, 17]:
        set_seed(42)
        m, _, _, _ = train_model(f"MLP_W{w}", MLPWindowSeq(window_size=w, embed_dim=32, hidden_dim=64, dropout=0.1), tr_loader, va_loader, epochs=6, lr=3e-3, wd=1e-4)
        ev_cb = eval_full(m, test_loaders["CB513"], crit)
        ev_va = eval_full(m, va_loader, crit)
        window_ablation.append({"window": w, "val_q3": ev_va["q3"], "cb513_q3": ev_cb["q3"], "cb513_sov": ev_cb["sov"]})

    print("\n=== 5. Regularization Ablation (CNN-BiLSTM-Attn) ===")
    reg_ablation = []
    for label, drop, wd in [("No Regularization", 0.0, 0.0), ("Dropout 0.3 + WD 1e-4", 0.3, 1e-4)]:
        set_seed(42)
        m, hist, _, _ = train_model(label, CNNBiLSTMAttnSeq(embed_dim=32, cnn_channels=64, hidden_dim=64, num_layers=2, dropout=drop), tr_loader, va_loader, epochs=10, lr=2e-3, wd=wd)
        ev_cb = eval_full(m, test_loaders["CB513"], crit)
        reg_ablation.append({
            "setting": label,
            "dropout": drop,
            "weight_decay": wd,
            "final_train_loss": hist[-1]["train_loss"],
            "best_val_loss": min(h["val_loss"] for h in hist),
            "cb513_q3": ev_cb["q3"],
            "cb513_sov": ev_cb["sov"],
            "history": hist,
        })

    print("\n=== 6. Embedding Ablation (CNN-BiLSTM-Attn: one-hot vs learned) ===")
    emb_ablation = []
    for etype in ["onehot", "learned"]:
        set_seed(42)
        m, _, _, _ = train_model(f"Attn_{etype}", CNNBiLSTMAttnSeq(embed_dim=32, cnn_channels=64, hidden_dim=64, num_layers=2, dropout=0.3, embed_type=etype), tr_loader, va_loader, epochs=8, lr=2e-3, wd=1e-4)
        ev_cb = eval_full(m, test_loaders["CB513"], crit)
        ev_ts = eval_full(m, test_loaders["TS115"], crit)
        emb_ablation.append({"embed_type": etype, "cb513_q3": ev_cb["q3"], "ts115_q3": ev_ts["q3"], "cb513_sov": ev_cb["sov"]})

    print("\n=== 7. Vanishing Gradient Experiment ===")
    vanish = vanishing_gradient_experiment()

    # Save full results JSON
    results = {
        "meta": {
            "train_proteins": len(train_sub),
            "val_proteins": len(val_sub),
            "cb513_proteins": len(cb513),
            "ts115_proteins": len(ts115),
            "casp12_proteins": len(casp12),
            "max_len": max_len,
            "device": "cpu",
        },
        "numpy_lstm_check": lstm_check,
        "model_ladder": ladder_results,
        "window_ablation": window_ablation,
        "regularization_ablation": reg_ablation,
        "embedding_ablation": emb_ablation,
        "vanishing_gradient": vanish,
    }
    (web_data_dir / "results.json").write_text(json.dumps(results, indent=2))
    print(f"Wrote {web_data_dir / 'results.json'}")

    print("\n=== 8. Exporting Curated 3D Proteins ===")
    curated = pick_curated_proteins({"CB513": cb513, "TS115": ts115, "CASP12": casp12})
    from src.data import encode_sequence
    for idx_p, item in enumerate(curated):
        x = torch.tensor([encode_sequence(item["seq"])], dtype=torch.long)
        preds = {}
        attn_weights = []
        with torch.no_grad():
            for mname, model in trained_models.items():
                model.eval()
                logits, attn = forward_model(model, x)
                p_ids = logits.argmax(dim=1)[0].cpu().numpy()
                p_str = "".join(IDX_TO_LABEL[int(v)] for v in p_ids)
                q3 = round(float(np.mean([a == b for a, b in zip(item["true_q3"], p_str)])), 4)
                preds[mname] = {"q3_str": p_str, "acc": q3}
                if attn is not None:
                    a = attn[0].cpu().numpy()
                    # Normalize 0..1 for visualization intensity
                    a_norm = (a - a.min()) / (a.max() - a.min() + 1e-12)
                    attn_weights = [round(float(v), 4) for v in a_norm]
        item["predictions"] = preds
        item["attention"] = attn_weights
        # Generate smooth 3D coordinates from ground truth AND best model prediction
        item["coords_true"] = generate_3d_backbone(item["true_q3"], seed=idx_p + 1)
        item["coords_pred"] = generate_3d_backbone(preds["CNN-BiLSTM-Attn"]["q3_str"], seed=idx_p + 1)

    (web_data_dir / "proteins.json").write_text(json.dumps(curated, indent=2))
    print(f"Wrote {len(curated)} curated 3D proteins to {web_data_dir / 'proteins.json'}")
    print("\nALL DONE!")


if __name__ == "__main__":
    main()
