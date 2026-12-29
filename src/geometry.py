"""Generate realistic 3D C-alpha backbone coordinates from Q3 secondary structure.

Produces smooth, centered 3D coordinates directly from secondary structure
geometry:
  - H (alpha-helix): right-handed spiral, ~3.6 residues/turn, rise 1.5 A, radius 2.3 A
  - E (beta-strand): extended pleated ribbon, rise 3.3 A, alternating zig-zag
  - C (coil/loop):   gentle curved turns that fold the chain into a compact globe
"""

from __future__ import annotations

import math
import numpy as np


def _rotate_axis(v: np.ndarray, axis: np.ndarray, angle: float) -> np.ndarray:
    axis = axis / (np.linalg.norm(axis) + 1e-12)
    c, s = math.cos(angle), math.sin(angle)
    return v * c + np.cross(axis, v) * s + axis * np.dot(axis, v) * (1.0 - c)


def generate_3d_backbone(q3: str, seed: int = 0) -> list[list[float]]:
    """Return list of [x, y, z] coordinates (centered, rounded to 3 decimals)."""
    n = len(q3)
    if n == 0:
        return []
    rng = np.random.default_rng(seed)
    coords = np.zeros((n, 3), dtype=float)

    # Current local frame (origin, forward tangent, normal, binormal)
    pos = np.zeros(3, dtype=float)
    fwd = np.array([1.0, 0.0, 0.0])
    up = np.array([0.0, 1.0, 0.0])
    side = np.cross(fwd, up)

    i = 0
    seg_idx = 0
    while i < n:
        ss = q3[i]
        j = i
        while j < n and q3[j] == ss:
            j += 1
        seg_len = j - i

        if ss == "H":
            # Ideal right-handed alpha-helix
            r = 2.3
            dtheta = 2.0 * math.pi / 3.6
            dz = 1.5
            for k in range(seg_len):
                ang = k * dtheta
                p = pos + fwd * (k * dz) + up * (r * math.cos(ang)) + side * (r * math.sin(ang))
                coords[i + k] = p
            pos = coords[j - 1] + fwd * dz
        elif ss == "E":
            # Extended pleated beta-strand
            dz = 3.3
            amp = 0.65
            for k in range(seg_len):
                zig = amp if (k % 2 == 0) else -amp
                coords[i + k] = pos + fwd * (k * dz) + up * zig
            pos = coords[j - 1] + fwd * 2.8
        else:
            # Smooth flexible coil turning gently to create compact globular fold
            turn_yaw = (0.48 + 0.12 * (seg_idx % 3)) * (1.0 if seg_idx % 2 == 0 else -1.0)
            turn_pitch = 0.25 * math.sin(seg_idx * 1.7 + 0.4)
            step = 3.5
            for k in range(seg_len):
                yaw_k = turn_yaw / max(seg_len, 1) + float(rng.normal(0.0, 0.08))
                pitch_k = turn_pitch / max(seg_len, 1) + float(rng.normal(0.0, 0.06))
                fwd = _rotate_axis(fwd, up, yaw_k)
                up = _rotate_axis(up, fwd, pitch_k)
                fwd = fwd / (np.linalg.norm(fwd) + 1e-12)
                up = up - fwd * np.dot(up, fwd)
                up = up / (np.linalg.norm(up) + 1e-12)
                side = np.cross(fwd, up)
                pos = pos + fwd * step
                coords[i + k] = pos
            # Extra loop turn leaving coil so helices/strands pack nicely
            bend = math.pi * (0.45 if seg_len >= 4 else 0.22) * (1.0 if seg_idx % 2 == 0 else -1.0)
            fwd = _rotate_axis(fwd, up, bend)
            fwd = fwd / (np.linalg.norm(fwd) + 1e-12)
            side = np.cross(fwd, up)
            side = side / (np.linalg.norm(side) + 1e-12)
            up = np.cross(side, fwd)

        i = j
        seg_idx += 1

    # Center coordinates at origin
    coords -= coords.mean(axis=0, keepdims=True)
    return [[round(float(x), 3), round(float(y), 3), round(float(z), 3)] for x, y, z in coords]
