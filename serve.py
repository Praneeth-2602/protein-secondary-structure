"""Zero-dependency HTTP server for the Protein Secondary Structure 3D Frontend.

Serves static files from ``web/`` and exposes ``POST /api/predict`` for live
``CNN-BiLSTM-Attn`` secondary structure prediction + attention + 3D backbone
coordinates on any custom amino-acid sequence.

Usage:
    .venv/bin/python serve.py            # http://127.0.0.1:8080
    .venv/bin/python serve.py --port 8090
"""

from __future__ import annotations

import argparse
import functools
import json
import sys
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from src.data import encode_sequence, IDX_TO_LABEL, AMINO_ACIDS
from src.geometry import generate_3d_backbone
from src.models.wrappers import (
    MLPWindowSeq,
    CNN1DSeq,
    RNNSeq,
    CNNBiLSTMAttnSeq,
)

MODEL_SPECS = [
    ("MLP", "mlp.pt", lambda: MLPWindowSeq(window_size=13, embed_dim=32, hidden_dim=64, dropout=0.1)),
    ("CNN1D", "cnn1d.pt", lambda: CNN1DSeq(embed_dim=32, channels=64, dropout=0.2)),
    ("VanillaRNN", "vanillarnn.pt", lambda: RNNSeq("rnn", embed_dim=32, hidden_dim=64, dropout=0.2)),
    ("LSTM", "lstm.pt", lambda: RNNSeq("lstm", embed_dim=32, hidden_dim=64, dropout=0.2)),
    ("GRU", "gru.pt", lambda: RNNSeq("gru", embed_dim=32, hidden_dim=64, dropout=0.2)),
    ("CNN-BiLSTM-Attn", "cnn_bilstm_attn.pt", lambda: CNNBiLSTMAttnSeq(embed_dim=32, cnn_channels=64, hidden_dim=64, num_layers=2, dropout=0.3)),
]
_MODELS = None


def get_models():
    global _MODELS
    if _MODELS is not None:
        return _MODELS
    loaded = {}
    for name, fname, factory in MODEL_SPECS:
        ckpt = ROOT / "artifacts" / "models" / fname
        if ckpt.exists():
            m = factory()
            m.load_state_dict(torch.load(ckpt, map_location="cpu", weights_only=True))
            m.eval()
            loaded[name] = m
    _MODELS = loaded
    return _MODELS


class Handler(SimpleHTTPRequestHandler):
    def end_headers(self):
        self.send_header("Access-Control-Allow-Origin", "*")
        super().end_headers()

    def do_OPTIONS(self):
        self.send_response(204)
        self.send_header("Access-Control-Allow-Methods", "POST, GET, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.end_headers()

    def do_POST(self):
        if self.path != "/api/predict":
            self.send_error(404, "Not found")
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length).decode("utf-8"))
            raw_seq = str(body.get("sequence", "")).upper().strip()
            seq = "".join(ch for ch in raw_seq if ch.isalpha())
            if len(seq) < 5:
                self._json(400, {"error": "Sequence must contain at least 5 amino-acid letters."})
                return
            if len(seq) > 600:
                seq = seq[:600]
            models = get_models()
            if not models:
                self._json(503, {"error": "Model checkpoints not found. Run run_pipeline.py first."})
                return
            x = torch.tensor([encode_sequence(seq)], dtype=torch.long)
            preds_out = {}
            attn_norm = []
            ref_str = ""
            with torch.no_grad():
                for mname, m in models.items():
                    out = m(x)
                    logits = out[0] if isinstance(out, tuple) else out
                    attn = out[1] if isinstance(out, tuple) else None
                    p_ids = logits.argmax(dim=1)[0].cpu().numpy()
                    p_str = "".join(IDX_TO_LABEL[int(v)] for v in p_ids)
                    preds_out[mname] = {"q3_str": p_str, "acc": 1.0}
                    if mname == "CNN-BiLSTM-Attn" or not ref_str:
                        ref_str = p_str
                    if attn is not None:
                        a = attn[0].cpu().numpy()
                        attn_norm = ((a - a.min()) / (a.max() - a.min() + 1e-12)).tolist()
            # Measure agreement vs CNN-BiLSTM-Attn consensus reference
            for mname in preds_out:
                s = preds_out[mname]["q3_str"]
                preds_out[mname]["acc"] = round(float(np.mean([a == b for a, b in zip(ref_str, s)])), 4)
            seed = sum(ord(c) for c in seq) % 997
            coords = generate_3d_backbone(ref_str, seed=seed)
            valid_aa = set(AMINO_ACIDS)
            unknown_count = sum(1 for c in seq if c not in valid_aa)
            self._json(200, {
                "name": body.get("name", "Custom Sequence"),
                "dataset": "Custom",
                "length": len(seq),
                "seq": seq,
                "true_q3": ref_str,
                "unknown_count": unknown_count,
                "predictions": preds_out,
                "attention": [round(float(v), 4) for v in attn_norm],
                "coords_true": coords,
                "coords_pred": coords,
            })
        except Exception as exc:
            self._json(500, {"error": str(exc)})

    def _json(self, status: int, payload: dict):
        data = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, fmt, *args):
        return  # quiet clean console


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()
    dist_dir = ROOT / "web" / "dist"
    web_dir = str(dist_dir if dist_dir.exists() else ROOT / "web")
    handler = functools.partial(Handler, directory=web_dir)
    server = ThreadingHTTPServer((args.host, args.port), handler)
    print(f"Protein SS 3D Explorer running at http://{args.host}:{args.port}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopped.")


if __name__ == "__main__":
    main()
