import { useState } from "react";

const SAMPLE_SEQ =
  "MNIFEMLRIDEGLRLKIYKDTEGYYTIGIGHLLTKSPSLNAAKSELDKAIGRNTNGVITKDEAEKLFNQDVDAAVRGILRNAKLKPVYDSLDAVRRAALINMVFQMGETGVAGFTNSLRMLQQKRWDEAAVNLAKSRWYNQTPNRAKRVITTFRTGTWDAYKNL";

export default function PredictView({ onPredicted }) {
  const [name, setName] = useState("My Custom Protein");
  const [seq, setSeq] = useState(SAMPLE_SEQ);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");

  const handlePredict = async () => {
    setError("");
    setLoading(true);
    try {
      const apiBase = location.protocol === "file:" ? "http://127.0.0.1:8765" : "";
      const resp = await fetch(`${apiBase}/api/predict`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ name: name.trim() || "Custom Sequence", sequence: seq.trim() }),
      });
      const data = await resp.json();
      if (!resp.ok) throw new Error(data.error || "Prediction failed");
      data.id = `custom_${Date.now()}`;
      onPredicted(data);
    } catch (e) {
      setError(`Could not reach /api/predict (${e.message}). Make sure serve.py is running on port 8765.`);
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="predict-wrap">
      <div className="card">
        <div className="card-title">Predict &amp; Visualize Any Amino-Acid Sequence (CNN-BiLSTM-Attn)</div>
        <div className="control-group">
          <label className="ctrl-label" htmlFor="custom-name">Label</label>
          <input id="custom-name" type="text" value={name} onChange={(e) => setName(e.target.value)} />
        </div>
        <div className="control-group">
          <label className="ctrl-label" htmlFor="custom-seq">
            Amino-Acid Sequence (single-letter codes, 5–600 residues)
          </label>
          <textarea
            id="custom-seq"
            rows={6}
            className="mono"
            value={seq}
            onChange={(e) => setSeq(e.target.value)}
          />
        </div>
        <div style={{ display: "flex", gap: 10, alignItems: "center" }}>
          <button className="btn-primary" onClick={handlePredict} disabled={loading}>
            {loading ? "Predicting…" : "Predict & Open in 3D"}
          </button>
          <span style={{ fontSize: 12, color: "var(--muted)" }}>
            Served via <code className="mono">python serve.py</code> (port 8765).
          </span>
        </div>
        {error && <div className="msg-err" style={{ display: "block", marginTop: 10 }}>{error}</div>}
      </div>
    </div>
  );
}
