import { useState } from "react";

const fmtPct = (v) => (v == null ? "—" : `${(v * 100).toFixed(1)}%`);

function LadderChart({ ladder }) {
  const names = Object.keys(ladder);
  const w = 640, h = 230, pad = { l: 42, r: 16, t: 18, b: 44 };
  const iw = w - pad.l - pad.r, ih = h - pad.t - pad.b;
  const sets = ["CB513", "TS115", "CASP12"];
  const colors = { CB513: "#22d3ee", TS115: "#f59e0b", CASP12: "#10b981" };
  const minY = 0.45, maxY = 0.80;
  const yOf = (v) => pad.t + ih * (1 - (Math.max(minY, Math.min(maxY, v)) - minY) / (maxY - minY));
  const gw = iw / names.length;
  const bw = (gw - 16) / sets.length;

  return (
    <svg viewBox={`0 0 ${w} ${h}`} style={{ width: "100%", height: "auto" }}>
      {[0.5, 0.6, 0.7, 0.8].map((t) => (
        <g key={t}>
          <line x1={pad.l} x2={w - pad.r} y1={yOf(t)} y2={yOf(t)} stroke="rgba(148,163,184,0.16)" />
          <text x={pad.l - 6} y={yOf(t) + 4} textAnchor="end" fill="#94a3b8" fontSize="10">{Math.round(t * 100)}%</text>
        </g>
      ))}
      {names.map((nm, gi) => (
        <g key={nm}>
          {sets.map((ds, si) => {
            const val = ladder[nm].metrics[ds].q3;
            const x = pad.l + gi * gw + 8 + si * bw;
            const y = yOf(val);
            return (
              <rect key={ds} x={x} y={y} width={bw - 2} height={pad.t + ih - y} rx="3" fill={colors[ds]} opacity="0.9">
                <title>{`${nm} ${ds}: ${fmtPct(val)}`}</title>
              </rect>
            );
          })}
          <text x={pad.l + gi * gw + gw / 2} y={h - 22} textAnchor="middle" fill="#cbd5e1" fontSize="10">
            {nm.replace("CNN-BiLSTM-Attn", "BiLSTM+Attn")}
          </text>
        </g>
      ))}
      {sets.map((ds, i) => (
        <g key={ds}>
          <rect x={pad.l + i * 74} y={h - 12} width="9" height="9" rx="2" fill={colors[ds]} />
          <text x={pad.l + i * 74 + 13} y={h - 4} fill="#94a3b8" fontSize="10">{ds}</text>
        </g>
      ))}
    </svg>
  );
}

function VanishChart({ vg }) {
  const w = 520, h = 210, pad = { l: 48, r: 16, t: 16, b: 36 };
  const iw = w - pad.l - pad.r, ih = h - pad.t - pad.b;
  const colors = { RNN: "#ef4444", LSTM: "#22d3ee", GRU: "#f59e0b" };
  const minLog = -7, maxLog = 0;
  const xOf = (i) => pad.l + (iw * i) / (vg.lengths.length - 1);
  const yOf = (v) => pad.t + ih * (1 - (Math.max(minLog, Math.min(maxLog, Math.log10(Math.max(v, 1e-7)))) - minLog) / (maxLog - minLog));

  return (
    <svg viewBox={`0 0 ${w} ${h}`} style={{ width: "100%", height: "auto" }}>
      {[-6, -4, -2, 0].map((lv) => {
        const yy = pad.t + ih * (1 - (lv - minLog) / (maxLog - minLog));
        return (
          <g key={lv}>
            <line x1={pad.l} x2={w - pad.r} y1={yy} y2={yy} stroke="rgba(148,163,184,0.16)" />
            <text x={pad.l - 6} y={yy + 4} textAnchor="end" fill="#94a3b8" fontSize="10">{`1e${lv}`}</text>
          </g>
        );
      })}
      {vg.lengths.map((L, i) => (
        <text key={L} x={xOf(i)} y={h - 16} textAnchor="middle" fill="#94a3b8" fontSize="10">{`L=${L}`}</text>
      ))}
      {Object.entries(vg.ratios).map(([kind, arr], ki) => (
        <g key={kind}>
          <polyline fill="none" stroke={colors[kind]} strokeWidth="2.4" points={arr.map((v, i) => `${xOf(i)},${yOf(v)}`).join(" ")} />
          {arr.map((v, i) => (
            <circle key={i} cx={xOf(i)} cy={yOf(v)} r="3.4" fill={colors[kind]}>
              <title>{`${kind} L=${vg.lengths[i]}: ${v}`}</title>
            </circle>
          ))}
          <rect x={pad.l + ki * 68} y={h - 8} width="10" height="3" fill={colors[kind]} />
          <text x={pad.l + ki * 68 + 14} y={h - 3} fill="#cbd5e1" fontSize="10">{kind}</text>
        </g>
      ))}
    </svg>
  );
}

export default function BenchmarksView({ results }) {
  const ladder = results.model_ladder;
  const names = Object.keys(ladder);
  const [cmModel, setCmModel] = useState("CNN-BiLSTM-Attn");
  const [cmDs, setCmDs] = useState("CB513");
  const cm = ladder[cmModel].metrics[cmDs].confusion;
  const labels = ["H", "E", "C"];
  const chk = results.numpy_lstm_check;

  return (
    <div className="dash-wrap">
      <div className="dash-grid-2">
        <div className="card">
          <div className="card-title">Model Ladder — Q3 Accuracy Across Benchmarks</div>
          <LadderChart ladder={ladder} />
        </div>
        <div className="card">
          <div className="card-title">From-Scratch NumPy LSTM Verification</div>
          <div className="stat-grid" style={{ marginBottom: 10 }}>
            <div className="stat-box">
              <div className="stat-val" style={{ color: "var(--ok)", fontSize: 17 }}>{chk.max_abs_grad_diff.toExponential(2)}</div>
              <div className="stat-lbl">Max Grad Diff ({chk.passed ? "PASS" : "FAIL"})</div>
            </div>
            <div className="stat-box">
              <div className="stat-val" style={{ color: "var(--helix)", fontSize: 17 }}>{chk.pytorch_parity_h.toExponential(2)}</div>
              <div className="stat-lbl">PyTorch h Parity</div>
            </div>
          </div>
          <div className="mono" style={{ fontSize: 11.5, color: "var(--muted)" }}>
            Cell state parity (c): <span style={{ color: "#fff" }}>{chk.pytorch_parity_c.toExponential(2)}</span><br />
            Verified all 12 LSTMCell parameters against central finite differences (ε = 1e-6) and PyTorch nn.LSTMCell.
          </div>
        </div>
      </div>

      <div className="card">
        <div className="card-title">Detailed Model Ladder Table (CB513 / TS115 / CASP12 / Val)</div>
        <div style={{ overflowX: "auto" }}>
          <table className="data-tbl">
            <thead>
              <tr><th>Model</th><th>Params</th><th>Val Q3</th><th>CB513 Q3</th><th>CB513 SOV</th><th>TS115 Q3</th><th>CASP12 Q3</th><th>Train (s)</th></tr>
            </thead>
            <tbody>
              {names.map((nm) => {
                const r = ladder[nm];
                return (
                  <tr key={nm}>
                    <td><strong>{nm}</strong></td>
                    <td>{r.params.toLocaleString()}</td>
                    <td>{fmtPct(r.metrics.Val.q3)}</td>
                    <td style={{ color: "var(--helix)", fontWeight: 700 }}>{fmtPct(r.metrics.CB513.q3)}</td>
                    <td>{fmtPct(r.metrics.CB513.sov)}</td>
                    <td>{fmtPct(r.metrics.TS115.q3)}</td>
                    <td>{fmtPct(r.metrics.CASP12.q3)}</td>
                    <td>{r.train_time_s}</td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      </div>

      <div className="dash-grid-2">
        <div className="card">
          <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: 6 }}>
            <div className="card-title" style={{ margin: 0 }}>Confusion Matrix (H / E / C)</div>
            <div style={{ display: "flex", gap: 6 }}>
              <select value={cmModel} onChange={(e) => setCmModel(e.target.value)} style={{ width: 155 }}>
                {names.map((n) => <option key={n} value={n}>{n}</option>)}
              </select>
              <select value={cmDs} onChange={(e) => setCmDs(e.target.value)} style={{ width: 95 }}>
                {["CB513", "TS115", "CASP12", "Val"].map((d) => <option key={d} value={d}>{d}</option>)}
              </select>
            </div>
          </div>
          <div className="cm-grid">
            <div />
            {labels.map((l) => <div key={l} className="cm-hdr">Pred {l}</div>)}
            {cm.map((row, r) => {
              const sum = row.reduce((a, b) => a + b, 0) || 1;
              return (
                <div key={r} style={{ display: "contents" }}>
                  <div className="cm-hdr">True {labels[r]}</div>
                  {row.map((val, c) => {
                    const frac = val / sum;
                    const bg = r === c ? `rgba(34,211,238,${(0.08 + frac * 0.65).toFixed(2)})` : `rgba(239,68,68,${(frac * 0.55).toFixed(2)})`;
                    return (
                      <div key={c} className="cm-cell" style={{ background: bg }}>
                        <strong>{(frac * 100).toFixed(1)}%</strong>
                        <span>{val.toLocaleString()}</span>
                      </div>
                    );
                  })}
                </div>
              );
            })}
          </div>
        </div>
        <div className="card">
          <div className="card-title">Vanishing Gradient (||dL/dh₀|| / ||dL/dhₜ||)</div>
          <VanishChart vg={results.vanishing_gradient} />
        </div>
      </div>

      <div className="dash-grid-3">
        <div className="card">
          <div className="card-title">Window Size Ablation (MLP)</div>
          <table className="data-tbl">
            <thead><tr><th>Window</th><th>Val Q3</th><th>CB513 Q3</th><th>SOV</th></tr></thead>
            <tbody>
              {results.window_ablation.map((r) => (
                <tr key={r.window}><td>{`W=${r.window}`}</td><td>{fmtPct(r.val_q3)}</td><td>{fmtPct(r.cb513_q3)}</td><td>{fmtPct(r.cb513_sov)}</td></tr>
              ))}
            </tbody>
          </table>
        </div>
        <div className="card">
          <div className="card-title">Regularization Ablation</div>
          <table className="data-tbl">
            <thead><tr><th>Setting</th><th>Train Loss</th><th>Val Loss</th><th>CB513 Q3</th></tr></thead>
            <tbody>
              {results.regularization_ablation.map((r) => (
                <tr key={r.setting}><td>{r.setting}</td><td>{r.final_train_loss.toFixed(3)}</td><td>{r.best_val_loss.toFixed(3)}</td><td>{fmtPct(r.cb513_q3)}</td></tr>
              ))}
            </tbody>
          </table>
        </div>
        <div className="card">
          <div className="card-title">Embedding Ablation</div>
          <table className="data-tbl">
            <thead><tr><th>Embedding</th><th>CB513 Q3</th><th>TS115 Q3</th><th>SOV</th></tr></thead>
            <tbody>
              {results.embedding_ablation.map((r) => (
                <tr key={r.embed_type}><td>{r.embed_type}</td><td>{fmtPct(r.cb513_q3)}</td><td>{fmtPct(r.ts115_q3)}</td><td>{fmtPct(r.cb513_sov)}</td></tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>
    </div>
  );
}
