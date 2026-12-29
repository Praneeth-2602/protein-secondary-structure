import { useEffect, useState } from "react";
import ProteinCanvas3D from "./components/ProteinCanvas3D.jsx";
import SequenceTrack from "./components/SequenceTrack.jsx";
import BenchmarksView from "./components/BenchmarksView.jsx";
import PredictView from "./components/PredictView.jsx";

const SS_HEX = { H: "#22d3ee", E: "#f59e0b", C: "#94a3b8" };
const SS_NAME = { H: "α-Helix", E: "β-Strand", C: "Coil / Loop" };
const fmtPct = (v) => (v == null ? "—" : `${(v * 100).toFixed(1)}%`);

export default function App() {
  const [tab, setTab] = useState("explorer");
  const [results, setResults] = useState(null);
  const [proteins, setProteins] = useState([]);
  const [selectedId, setSelectedId] = useState(null);
  const [modelName, setModelName] = useState("CNN-BiLSTM-Attn");
  const [mode, setMode] = useState("pred");
  const [style, setStyle] = useState("ribbon");
  const [showAttn, setShowAttn] = useState(false);
  const [autoRotate, setAutoRotate] = useState(true);
  const [selectedRes, setSelectedRes] = useState(-1);
  const [resetSignal, setResetSignal] = useState(0);
  const [loadErr, setLoadErr] = useState("");

  useEffect(() => {
    const base = location.protocol === "file:" ? "http://127.0.0.1:8765/" : "/";
    Promise.all([
      fetch(`${base}data/results.json`).then((r) => r.json()),
      fetch(`${base}data/proteins.json`).then((r) => r.json()),
    ])
      .then(([res, prots]) => {
        setResults(res);
        setProteins(prots);
        if (prots.length) setSelectedId(prots[0].id);
      })
      .catch((e) => setLoadErr(e.message));
  }, []);

  const currentProt = proteins.find((p) => p.id === selectedId) || proteins[0] || null;
  const activeModel = currentProt?.predictions?.[modelName]
    ? modelName
    : currentProt
      ? Object.keys(currentProt.predictions)[0]
      : modelName;
  const predObj = currentProt?.predictions?.[activeModel];
  const compStr = currentProt && predObj ? (mode === "true" ? currentProt.true_q3 : predObj.q3_str) : "";
  const hCnt = (compStr.match(/H/g) || []).length;
  const eCnt = (compStr.match(/E/g) || []).length;
  const cCnt = compStr.length - hCnt - eCnt;

  const handleSelectProtein = (p) => {
    setSelectedId(p.id);
    setSelectedRes(-1);
    setResetSignal((s) => s + 1);
  };

  const handlePredicted = (data) => {
    setProteins((prev) => [data, ...prev]);
    setModelName("CNN-BiLSTM-Attn");
    setSelectedId(data.id);
    setSelectedRes(-1);
    setMode("pred");
    setTab("explorer");
    setResetSignal((s) => s + 1);
  };

  return (
    <>
      <header className="topbar">
        <div className="brand">
          <div className="brand-dot" />
          <h1>Protein SS 3D Explorer <span>React · Q3 (H/E/C)</span></h1>
        </div>
        <nav className="tabs">
          {[
            ["explorer", "3D Explorer"],
            ["benchmarks", "Benchmarks & Ablations"],
            ["predict", "Live Sequence Predictor"],
          ].map(([id, label]) => (
            <button key={id} className={`tab-btn ${tab === id ? "active" : ""}`} onClick={() => setTab(id)}>
              {label}
            </button>
          ))}
        </nav>
      </header>

      {loadErr && (
        <div className="msg-err" style={{ display: "block", margin: 16 }}>
          Failed to load data: {loadErr}
        </div>
      )}

      {tab === "explorer" && currentProt && predObj && (
        <div className="explorer-grid">
          <aside className="sidebar">
            <div className="card">
              <div className="card-title">Model</div>
              <select value={activeModel} onChange={(e) => setModelName(e.target.value)}>
                {Object.keys(results?.model_ladder || currentProt.predictions).map((nm) => (
                  <option key={nm} value={nm}>{nm}</option>
                ))}
              </select>
            </div>

            <div className="card">
              <div className="card-title">Display Controls</div>
              <div className="toggle-grid" style={{ marginBottom: 8 }}>
                {[["pred", "Predicted"], ["true", "Ground Truth"], ["error", "Error Overlay"]].map(([m, l]) => (
                  <button key={m} className={`chip-btn ${mode === m ? "active" : ""}`} onClick={() => setMode(m)}>
                    {l}
                  </button>
                ))}
                <button className={`chip-btn ${showAttn ? "active" : ""}`} onClick={() => setShowAttn((v) => !v)}>
                  Attn Glow
                </button>
              </div>
              <div className="toggle-grid" style={{ gridTemplateColumns: "1fr 1fr 1fr", marginBottom: 8 }}>
                {[["ribbon", "Ribbon"], ["tube", "Tube"], ["atoms", "Atoms"]].map(([s, l]) => (
                  <button key={s} className={`chip-btn ${style === s ? "active" : ""}`} onClick={() => setStyle(s)}>
                    {l}
                  </button>
                ))}
              </div>
              <div className="toggle-grid">
                <button className={`chip-btn ${autoRotate ? "active" : ""}`} onClick={() => setAutoRotate((v) => !v)}>
                  Auto-Rotate
                </button>
                <button className="chip-btn" onClick={() => setResetSignal((s) => s + 1)}>
                  Reset View
                </button>
              </div>
            </div>

            <div className="card" style={{ flex: 1, display: "flex", flexDirection: "column" }}>
              <div className="card-title">Proteins ({proteins.length})</div>
              <div className="prot-list">
                {proteins.map((p) => (
                  <button
                    key={p.id}
                    className={`prot-item ${p.id === currentProt.id ? "active" : ""}`}
                    onClick={() => handleSelectProtein(p)}
                  >
                    <div className="prot-item-top">
                      <span>{p.name}</span>
                      <span className="mono" style={{ color: "var(--helix)" }}>
                        {fmtPct(p.predictions[activeModel]?.acc ?? p.predictions["CNN-BiLSTM-Attn"]?.acc)}
                      </span>
                    </div>
                    <div className="prot-item-sub">{p.dataset} · {p.length} aa</div>
                  </button>
                ))}
              </div>
            </div>
          </aside>

          <main className="viewer-col">
            <div style={{ position: "relative", flex: 1, minHeight: 420, display: "flex" }}>
              <ProteinCanvas3D
                rawCoords={mode === "true" ? currentProt.coords_true : currentProt.coords_pred}
                seq={currentProt.seq}
                trueQ3={currentProt.true_q3}
                predQ3={predObj.q3_str}
                attn={currentProt.attention || []}
                mode={mode}
                style={style}
                showAttn={showAttn}
                autoRotate={autoRotate}
                selectedIdx={selectedRes}
                resetSignal={resetSignal}
                onSelectResidue={setSelectedRes}
                onToggleRotate={() => setAutoRotate((v) => !v)}
              />
              <div className="hud-top">
                <div className="hud-badge"><strong>{currentProt.name}</strong> · {currentProt.dataset} ({currentProt.length} aa)</div>
                <div className="hud-badge mono">{activeModel} Q3: {fmtPct(predObj.acc)}</div>
              </div>
              <div className="hud-bottom">
                <div className="legend">
                  <span><span className="leg-dot" style={{ background: "var(--helix)" }} />Helix (H)</span>
                  <span><span className="leg-dot" style={{ background: "var(--strand)" }} />Strand (E)</span>
                  <span><span className="leg-dot" style={{ background: "var(--coil)" }} />Coil (C)</span>
                  <span><span className="leg-dot" style={{ background: "var(--err)" }} />Error</span>
                </div>
                <div className="hud-badge" style={{ padding: "4px 9px", fontSize: 11, color: "var(--muted)" }}>
                  Drag: orbit · Scroll: zoom · Shift-drag: pan · R: reset · Space: rotate
                </div>
              </div>
            </div>

            <div className="card">
              <div className="card-title">Aligned Sequence · True Q3 · Predicted Q3 · Match · Attention</div>
              <SequenceTrack
                seq={currentProt.seq}
                trueQ3={currentProt.true_q3}
                predQ3={predObj.q3_str}
                attn={currentProt.attention || []}
                selectedIdx={selectedRes}
                onSelect={setSelectedRes}
              />
            </div>
          </main>

          <aside className="inspector">
            <div className="card">
              <div className="card-title">Protein Metrics</div>
              <div className="stat-grid">
                <div className="stat-box"><div className="stat-val">{fmtPct(predObj.acc)}</div><div className="stat-lbl">Protein Q3</div></div>
                <div className="stat-box"><div className="stat-val">{currentProt.length}</div><div className="stat-lbl">Residues</div></div>
              </div>
              <div style={{ marginTop: 12 }}>
                <div style={{ display: "flex", justifyContent: "space-between", fontSize: 11.5, color: "var(--muted)" }}>
                  <span>Composition ({mode === "true" ? "True" : "Pred"})</span>
                  <span className="mono">{`H:${hCnt} E:${eCnt} C:${cCnt}`}</span>
                </div>
                <div className="comp-bar">
                  <div style={{ width: `${(100 * hCnt) / compStr.length}%`, background: "var(--helix)" }} />
                  <div style={{ width: `${(100 * eCnt) / compStr.length}%`, background: "var(--strand)" }} />
                  <div style={{ width: `${(100 * cCnt) / compStr.length}%`, background: "var(--coil)" }} />
                </div>
              </div>
            </div>

            <div className="card">
              <div className="card-title">Selected Residue</div>
              {selectedRes >= 0 ? (
                <div style={{ fontSize: 12.5 }}>
                  <div className="mono" style={{ fontSize: 13, color: "#fff", marginBottom: 6 }}>
                    Residue #{selectedRes + 1}: <strong>{currentProt.seq[selectedRes]}</strong>
                  </div>
                  <div>Ground Truth: <span className="mono" style={{ color: SS_HEX[currentProt.true_q3[selectedRes]] }}>{currentProt.true_q3[selectedRes]} ({SS_NAME[currentProt.true_q3[selectedRes]]})</span></div>
                  <div>Predicted: <span className="mono" style={{ color: SS_HEX[predObj.q3_str[selectedRes]] }}>{predObj.q3_str[selectedRes]} ({SS_NAME[predObj.q3_str[selectedRes]]})</span></div>
                  <div>Status: <strong style={{ color: currentProt.true_q3[selectedRes] === predObj.q3_str[selectedRes] ? "var(--ok)" : "var(--err)" }}>
                    {currentProt.true_q3[selectedRes] === predObj.q3_str[selectedRes] ? "Correct" : "Mismatch"}
                  </strong></div>
                  <div>Attention: <span className="mono">{currentProt.attention?.[selectedRes] != null ? currentProt.attention[selectedRes].toFixed(3) : "—"}</span></div>
                </div>
              ) : (
                <div style={{ fontSize: 12.5, color: "var(--muted)" }}>
                  Click a residue in the 3D ribbon or sequence strip to inspect details.
                </div>
              )}
            </div>

            <div className="card">
              <div className="card-title">All Models on This Protein</div>
              <table className="data-tbl">
                <thead><tr><th>Model</th><th>Q3</th></tr></thead>
                <tbody>
                  {Object.entries(currentProt.predictions).map(([nm, info]) => (
                    <tr key={nm} style={{ color: nm === activeModel ? "#fff" : "var(--muted)", fontWeight: nm === activeModel ? 700 : 400 }}>
                      <td>{nm}</td>
                      <td>{fmtPct(info.acc)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </aside>
        </div>
      )}

      {tab === "benchmarks" && results && <BenchmarksView results={results} />}
      {tab === "predict" && <PredictView onPredicted={handlePredicted} />}
    </>
  );
}
