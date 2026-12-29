import { useEffect, useRef, useState } from "react";

const SS_COLORS = {
  H: [34, 211, 238],
  E: [245, 158, 11],
  C: [148, 163, 184],
};
const ERR_COLOR = [239, 68, 68];
const OK_COLOR = [16, 185, 129];

function catmullRom(p0, p1, p2, p3, t) {
  const t2 = t * t;
  const t3 = t2 * t;
  return [0, 1, 2].map(
    (k) =>
      0.5 *
      (2 * p1[k] +
        (-p0[k] + p2[k]) * t +
        (2 * p0[k] - 5 * p1[k] + 4 * p2[k] - p3[k]) * t2 +
        (-p0[k] + 3 * p1[k] - 3 * p2[k] + p3[k]) * t3)
  );
}

function centerAndSmooth(rawCoords) {
  if (!rawCoords?.length) return { coords: [], smoothPts: [], maxR: 1 };
  let minX = Infinity, maxX = -Infinity;
  let minY = Infinity, maxY = -Infinity;
  let minZ = Infinity, maxZ = -Infinity;
  for (const [x, y, z] of rawCoords) {
    if (x < minX) minX = x; if (x > maxX) maxX = x;
    if (y < minY) minY = y; if (y > maxY) maxY = y;
    if (z < minZ) minZ = z; if (z > maxZ) maxZ = z;
  }
  const cx = (minX + maxX) * 0.5;
  const cy = (minY + maxY) * 0.5;
  const cz = (minZ + maxZ) * 0.5;
  const coords = rawCoords.map(([x, y, z]) => [x - cx, y - cy, z - cz]);
  let maxR = 1;
  for (const [x, y, z] of coords) {
    const r = Math.hypot(x, y, z);
    if (r > maxR) maxR = r;
  }
  const smoothPts = [];
  const n = coords.length;
  if (n >= 2) {
    const sub = n > 280 ? 2 : 4;
    for (let i = 0; i < n - 1; i++) {
      const p0 = coords[Math.max(0, i - 1)];
      const p1 = coords[i];
      const p2 = coords[i + 1];
      const p3 = coords[Math.min(n - 1, i + 2)];
      for (let s = 0; s < sub; s++) {
        const t = s / sub;
        smoothPts.push({ p: catmullRom(p0, p1, p2, p3, t), idx: i, t });
      }
    }
    smoothPts.push({ p: coords[n - 1], idx: n - 1, t: 0 });
  }
  return { coords, smoothPts, maxR };
}

export default function ProteinCanvas3D({
  rawCoords,
  seq,
  trueQ3,
  predQ3,
  attn,
  mode,
  style,
  showAttn,
  autoRotate,
  selectedIdx,
  resetSignal,
  onSelectResidue,
  onToggleRotate,
}) {
  const wrapRef = useRef(null);
  const canvasRef = useRef(null);
  const [tooltip, setTooltip] = useState(null);

  const stateRef = useRef({
    coords: [],
    smoothPts: [],
    maxR: 1,
    yaw: 0.55,
    pitch: 0.3,
    zoom: 10,
    panX: 0,
    panY: 0,
    width: 640,
    height: 460,
    dragging: false,
    panning: false,
    lastX: 0,
    lastY: 0,
    downX: 0,
    downY: 0,
    hoveredIdx: -1,
    projected: [],
  });

  const propsRef = useRef({ seq, trueQ3, predQ3, attn, mode, style, showAttn, autoRotate, selectedIdx });
  propsRef.current = { seq, trueQ3, predQ3, attn, mode, style, showAttn, autoRotate, selectedIdx };

  const fitCamera = () => {
    const st = stateRef.current;
    const minDim = Math.min(st.width, st.height);
    if (minDim > 40) {
      st.zoom = (minDim * 0.40) / Math.max(st.maxR, 1);
    }
    st.panX = 0;
    st.panY = 0;
  };

  // Re-center and fit whenever protein coordinates change
  useEffect(() => {
    const { coords, smoothPts, maxR } = centerAndSmooth(rawCoords);
    const st = stateRef.current;
    st.coords = coords;
    st.smoothPts = smoothPts;
    st.maxR = maxR;
    st.yaw = 0.55;
    st.pitch = 0.3;
    fitCamera();
  }, [rawCoords]);

  // Explicit camera reset button / shortcut
  useEffect(() => {
    if (resetSignal > 0) {
      const st = stateRef.current;
      st.yaw = 0.55;
      st.pitch = 0.3;
      fitCamera();
    }
  }, [resetSignal]);

  // ResizeObserver guarantees perfect centering after tab switches & window resizes
  useEffect(() => {
    const wrap = wrapRef.current;
    const canvas = canvasRef.current;
    if (!wrap || !canvas) return;
    const ctx = canvas.getContext("2d");

    const applySize = () => {
      const rect = wrap.getBoundingClientRect();
      if (rect.width < 20 || rect.height < 20) return;
      const dpr = Math.min(window.devicePixelRatio || 1, 2);
      stateRef.current.width = rect.width;
      stateRef.current.height = rect.height;
      canvas.width = Math.floor(rect.width * dpr);
      canvas.height = Math.floor(rect.height * dpr);
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      fitCamera();
    };

    const ro = new ResizeObserver(applySize);
    ro.observe(wrap);
    applySize();

    const onKey = (e) => {
      if (["INPUT", "TEXTAREA", "SELECT"].includes(e.target?.tagName)) return;
      if (e.key === "r" || e.key === "R") {
        stateRef.current.yaw = 0.55;
        stateRef.current.pitch = 0.3;
        fitCamera();
      } else if (e.key === " ") {
        e.preventDefault();
        onToggleRotate?.();
      }
    };
    window.addEventListener("keydown", onKey);

    let rafId = 0;
    const render = () => {
      const st = stateRef.current;
      const p = propsRef.current;
      if (p.autoRotate && !st.dragging) st.yaw += 0.0042;

      ctx.clearRect(0, 0, st.width, st.height);
      if (st.coords.length && st.width >= 20 && st.height >= 20) {
        const cy = Math.cos(st.yaw), sy = Math.sin(st.yaw);
        const cp = Math.cos(st.pitch), sp = Math.sin(st.pitch);
        const cx = st.width * 0.5 + st.panX;
        const cyMid = st.height * 0.5 + st.panY;
        const fov = Math.max(280, st.maxR * 6.5);

        const project = (pt) => {
          const [x, y, z] = pt;
          const rx = x * cy - z * sy;
          const rz0 = x * sy + z * cy;
          const ry = y * cp - rz0 * sp;
          const rz = y * sp + rz0 * cp;
          const denom = Math.max(80, fov - rz * 1.15);
          const persp = Math.min(2.4, Math.max(0.4, fov / denom));
          return { x: rx, y: ry, z: rz, sx: cx + rx * st.zoom * persp, sy: cyMid - ry * st.zoom * persp, persp };
        };

        const ssAt = (i) => (p.mode === "true" ? p.trueQ3[i] || "C" : p.predQ3[i] || "C");
        const colorAt = (i) =>
          p.mode === "error"
            ? p.trueQ3[i] === p.predQ3[i]
              ? OK_COLOR
              : ERR_COLOR
            : SS_COLORS[ssAt(i)] || SS_COLORS.C;

        // Subtle grounded reference ring
        ctx.save();
        ctx.strokeStyle = "rgba(56, 189, 248, 0.09)";
        ctx.lineWidth = 1;
        ctx.beginPath();
        const ringR = st.maxR * 0.92;
        const ringY = -st.maxR * 0.62;
        for (let k = 0; k <= 48; k++) {
          const a = (k / 48) * Math.PI * 2;
          const pr = project([ringR * Math.cos(a), ringY, ringR * Math.sin(a)]);
          if (k === 0) ctx.moveTo(pr.sx, pr.sy);
          else ctx.lineTo(pr.sx, pr.sy);
        }
        ctx.stroke();
        ctx.restore();

        const pts = [];
        let minZ = Infinity, maxZ = -Infinity;
        for (let i = 0; i < st.coords.length; i++) {
          const pr = project(st.coords[i]);
          if (pr.z < minZ) minZ = pr.z;
          if (pr.z > maxZ) maxZ = pr.z;
          pts.push({ i, ...pr });
        }
        st.projected = pts;
        const zRange = Math.max(maxZ - minZ, 1e-4);

        // Intra-helix H-bond hints
        if (p.style !== "atoms") {
          ctx.save();
          ctx.setLineDash([2, 3]);
          ctx.lineWidth = 1;
          for (let i = 0; i < pts.length - 4; i++) {
            if (ssAt(i) === "H" && ssAt(i + 4) === "H") {
              const a = pts[i], b = pts[i + 4];
              const shade = 0.14 + 0.18 * (((a.z + b.z) * 0.5 - minZ) / zRange);
              ctx.strokeStyle = `rgba(34,211,238,${shade.toFixed(2)})`;
              ctx.beginPath();
              ctx.moveTo(a.sx, a.sy);
              ctx.lineTo(b.sx, b.sy);
              ctx.stroke();
            }
          }
          ctx.restore();
        }

        const sPts = st.smoothPts.map((obj) => ({ ...obj, pr: project(obj.p) }));
        const segs = [];
        for (let k = 0; k < sPts.length - 1; k++) {
          segs.push({ a: sPts[k], b: sPts[k + 1], depth: (sPts[k].pr.z + sPts[k + 1].pr.z) * 0.5 });
        }
        segs.sort((u, v) => u.depth - v.depth);

        const scaleFactor = Math.min(1.6, Math.max(0.55, (st.zoom * st.maxR) / 170));
        for (const seg of segs) {
          const i = seg.a.idx;
          const ss = ssAt(i);
          const [cr, cg, cb] = colorAt(i);
          const shade = 0.36 + 0.64 * ((seg.depth - minZ) / zRange);
          const r = Math.round(cr * shade), g = Math.round(cg * shade), bl = Math.round(cb * shade);
          const pA = seg.a.pr, pB = seg.b.pr;
          let w = p.style === "ribbon" ? (ss === "H" ? 10.5 : ss === "E" ? 8.2 : 3.0) : p.style === "tube" ? (ss === "C" ? 4.2 : 6.0) : 2.4;
          w = Math.max(1.6, w * pA.persp * scaleFactor);

          if (p.style === "ribbon" && ss !== "C") {
            ctx.strokeStyle = `rgba(${cr},${cg},${cb},${0.16 * shade})`;
            ctx.lineWidth = w * 1.9;
            ctx.lineCap = "round";
            ctx.beginPath();
            ctx.moveTo(pA.sx, pA.sy);
            ctx.lineTo(pB.sx, pB.sy);
            ctx.stroke();
          }

          ctx.strokeStyle = `rgb(${r},${g},${bl})`;
          ctx.lineWidth = w;
          ctx.lineCap = "round";
          ctx.beginPath();
          ctx.moveTo(pA.sx, pA.sy);
          ctx.lineTo(pB.sx, pB.sy);
          ctx.stroke();

          ctx.strokeStyle = `rgba(255,255,255,${(ss === "C" ? 0.16 : 0.30) * shade})`;
          ctx.lineWidth = Math.max(0.8, w * 0.24);
          ctx.beginPath();
          ctx.moveTo(pA.sx - 0.8, pA.sy - 0.8);
          ctx.lineTo(pB.sx - 0.8, pB.sy - 0.8);
          ctx.stroke();

          if (p.style === "ribbon" && ss === "E" && seg.a.t >= 0.72 && ssAt(i + 1) !== "E") {
            const ang = Math.atan2(pB.sy - pA.sy, pB.sx - pA.sx);
            const hl = Math.max(7, w * 1.25);
            ctx.fillStyle = `rgb(${r},${g},${bl})`;
            ctx.beginPath();
            ctx.moveTo(pB.sx + Math.cos(ang) * hl * 0.55, pB.sy + Math.sin(ang) * hl * 0.55);
            ctx.lineTo(pB.sx + Math.cos(ang + 2.4) * hl, pB.sy + Math.sin(ang + 2.4) * hl);
            ctx.lineTo(pB.sx + Math.cos(ang - 2.4) * hl, pB.sy + Math.sin(ang - 2.4) * hl);
            ctx.closePath();
            ctx.fill();
          }
        }

        if (p.style === "atoms" || p.showAttn) {
          for (const pt of [...pts].sort((a, b) => a.z - b.z)) {
            const [cr, cg, cb] = colorAt(pt.i);
            const shade = 0.4 + 0.6 * ((pt.z - minZ) / zRange);
            if (p.style === "atoms") {
              const rad = Math.max(2.6, 4.8 * pt.persp * scaleFactor);
              ctx.fillStyle = `rgba(${Math.round(cr * shade)},${Math.round(cg * shade)},${Math.round(cb * shade)},0.95)`;
              ctx.beginPath();
              ctx.arc(pt.sx, pt.sy, rad, 0, Math.PI * 2);
              ctx.fill();
            }
            if (p.showAttn && (p.attn?.[pt.i] || 0) > 0.32) {
              const ai = p.attn[pt.i];
              const gr = ctx.createRadialGradient(pt.sx, pt.sy, 1, pt.sx, pt.sy, 6 + ai * 18 * pt.persp);
              gr.addColorStop(0, `rgba(56,189,248,${(ai * 0.55).toFixed(2)})`);
              gr.addColorStop(1, "rgba(56,189,248,0)");
              ctx.fillStyle = gr;
              ctx.beginPath();
              ctx.arc(pt.sx, pt.sy, 6 + ai * 18 * pt.persp, 0, Math.PI * 2);
              ctx.fill();
            }
          }
        }

        for (const ep of [
          { pt: pts[0], color: "#10b981", label: "N" },
          { pt: pts[pts.length - 1], color: "#f43f5e", label: "C" },
        ]) {
          ctx.fillStyle = ep.color;
          ctx.beginPath();
          ctx.arc(ep.pt.sx, ep.pt.sy, 5.5, 0, Math.PI * 2);
          ctx.fill();
          ctx.fillStyle = "#fff";
          ctx.font = "bold 10px sans-serif";
          ctx.fillText(ep.label, ep.pt.sx + 8, ep.pt.sy + 3.5);
        }

        for (const hi of [st.hoveredIdx, p.selectedIdx]) {
          if (hi >= 0 && hi < pts.length) {
            const pt = pts[hi];
            ctx.strokeStyle = hi === p.selectedIdx ? "#fff" : "#38bdf8";
            ctx.lineWidth = 2.4;
            ctx.beginPath();
            ctx.arc(pt.sx, pt.sy, 10, 0, Math.PI * 2);
            ctx.stroke();
          }
        }
      }
      rafId = requestAnimationFrame(render);
    };
    rafId = requestAnimationFrame(render);

    return () => {
      cancelAnimationFrame(rafId);
      ro.disconnect();
      window.removeEventListener("keydown", onKey);
    };
  }, []);

  const handlePointerDown = (e) => {
    const st = stateRef.current;
    st.dragging = true;
    st.panning = e.button === 2 || e.shiftKey;
    st.lastX = st.downX = e.clientX;
    st.lastY = st.downY = e.clientY;
    e.currentTarget.setPointerCapture(e.pointerId);
  };

  const handlePointerMove = (e) => {
    const st = stateRef.current;
    const rect = e.currentTarget.getBoundingClientRect();
    const mx = e.clientX - rect.left;
    const my = e.clientY - rect.top;
    if (st.dragging) {
      const dx = e.clientX - st.lastX;
      const dy = e.clientY - st.lastY;
      st.lastX = e.clientX;
      st.lastY = e.clientY;
      if (st.panning) { st.panX += dx; st.panY += dy; }
      else { st.yaw += dx * 0.0085; st.pitch = Math.max(-1.45, Math.min(1.45, st.pitch + dy * 0.0085)); }
      return;
    }
    let best = -1, bestD = 15, bestZ = -Infinity;
    for (const pt of st.projected) {
      const d = Math.hypot(pt.sx - mx, pt.sy - my);
      if (d < bestD && pt.z > bestZ) { best = pt.i; bestD = d; bestZ = pt.z; }
    }
    st.hoveredIdx = best;
    if (best >= 0) {
      setTooltip({
        idx: best,
        x: Math.min(st.width - 175, Math.max(8, mx + 14)),
        y: Math.max(8, my - 58),
      });
    } else {
      setTooltip(null);
    }
  };

  const handlePointerUp = (e) => {
    const st = stateRef.current;
    st.dragging = false;
    if (Math.hypot(e.clientX - st.downX, e.clientY - st.downY) < 5 && st.hoveredIdx >= 0) {
      onSelectResidue(st.hoveredIdx);
    }
  };

  const handleWheel = (e) => {
    const st = stateRef.current;
    const factor = e.deltaY > 0 ? 0.9 : 1.11;
    const minZ = Math.max(0.4, (Math.min(st.width, st.height) * 0.12) / Math.max(st.maxR, 1));
    st.zoom = Math.max(minZ, Math.min(minZ * 18, st.zoom * factor));
  };

  return (
    <div ref={wrapRef} className="viewport-wrap">
      <canvas
        ref={canvasRef}
        className="protein-canvas"
        onContextMenu={(e) => e.preventDefault()}
        onPointerDown={handlePointerDown}
        onPointerMove={handlePointerMove}
        onPointerUp={handlePointerUp}
        onPointerLeave={() => { stateRef.current.hoveredIdx = -1; setTooltip(null); }}
        onWheel={handleWheel}
        onDoubleClick={() => { stateRef.current.yaw = 0.55; stateRef.current.pitch = 0.3; fitCamera(); }}
      />
      {tooltip && (
        <div className="tooltip" style={{ display: "block", left: tooltip.x, top: tooltip.y }}>
          <strong>Res {tooltip.idx + 1}: {seq[tooltip.idx]}</strong><br />
          True: {trueQ3[tooltip.idx] || "-"} | Pred: {predQ3[tooltip.idx] || "-"}{" "}
          <span style={{ color: trueQ3[tooltip.idx] === predQ3[tooltip.idx] ? "#10b981" : "#ef4444" }}>
            ({trueQ3[tooltip.idx] === predQ3[tooltip.idx] ? "OK" : "ERR"})
          </span><br />
          Attn: {attn?.[tooltip.idx] != null ? attn[tooltip.idx].toFixed(2) : "—"}
        </div>
      )}
    </div>
  );
}
