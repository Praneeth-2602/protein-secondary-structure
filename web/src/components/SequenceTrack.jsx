import { useEffect, useRef } from "react";

const SS_HEX = { H: "#22d3ee", E: "#f59e0b", C: "#94a3b8" };

export default function SequenceTrack({ seq, trueQ3, predQ3, attn, selectedIdx, onSelect }) {
  const trackRef = useRef(null);

  useEffect(() => {
    if (selectedIdx < 0 || !trackRef.current) return;
    const el = trackRef.current.querySelector(`[data-idx="${selectedIdx}"]`);
    el?.scrollIntoView({ behavior: "smooth", inline: "center", block: "nearest" });
  }, [selectedIdx]);

  return (
    <div className="seq-strip">
      <div className="seq-track" ref={trackRef}>
        {seq.split("").map((aa, i) => {
          const t = trueQ3[i] || "C";
          const pr = predQ3[i] || "C";
          const ok = t === pr;
          const a = attn?.[i] ?? 0;
          return (
            <button
              key={i}
              type="button"
              data-idx={i}
              className={`res-cell ${i === selectedIdx ? "selected" : ""}`}
              onClick={() => onSelect(i)}
            >
              <span className="res-num">{(i + 1) % 5 === 0 || i === 0 ? i + 1 : "\u00A0"}</span>
              <strong>{aa}</strong>
              <span className="res-ss" style={{ background: SS_HEX[t] }} title={`True: ${t}`} />
              <span className="res-ss" style={{ background: SS_HEX[pr] }} title={`Pred: ${pr}`} />
              <span className="res-err-dot" style={{ background: ok ? "var(--ok)" : "var(--err)" }} />
              <span className="res-attn" style={{ opacity: Math.max(0.08, a) }} />
            </button>
          );
        })}
      </div>
    </div>
  );
}
