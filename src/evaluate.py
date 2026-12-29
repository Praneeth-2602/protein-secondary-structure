"""
Evaluation metrics: Q3 accuracy, per-class accuracy, confusion matrix.

No deep-learning background assumed: pure NumPy.

See docs/09-evaluation.md.
"""

import numpy as np


def q3_accuracy(y_true, y_pred):
    """
    Q3 accuracy: fraction of residues predicted correctly (H / E / C).

    y_true, y_pred: arrays of label IDs (0=H, 1=E, 2=C).
    Padding positions should already be masked out by the caller.
    """
    y_true = np.asarray(y_true).ravel()
    y_pred = np.asarray(y_pred).ravel()
    if len(y_true) == 0:
        return 0.0
    return float(np.mean(y_true == y_pred))


def per_class_accuracy(y_true, y_pred):
    """
    Per-class accuracy for H, E, C.

    Returns dict: {"H": acc, "E": acc, "C": acc}
    """
    y_true = np.asarray(y_true).ravel()
    y_pred = np.asarray(y_pred).ravel()
    class_names = {0: "H", 1: "E", 2: "C"}
    result = {}
    for cls_id, cls_name in class_names.items():
        mask = y_true == cls_id
        if mask.sum() == 0:
            result[cls_name] = 0.0
        else:
            result[cls_name] = float(np.mean(y_pred[mask] == cls_id))
    return result


def confusion_matrix(y_true, y_pred, num_classes=3):
    """
    Compute a num_classes x num_classes confusion matrix.

    Rows = true class, columns = predicted class. Diagonal = correct.
    """
    y_true = np.asarray(y_true).ravel()
    y_pred = np.asarray(y_pred).ravel()
    cm = np.zeros((num_classes, num_classes), dtype=int)
    for t, p in zip(y_true, y_pred):
        cm[int(t), int(p)] += 1
    return cm


def mask_padding(y_true, y_pred, mask):
    """
    Remove padding positions from y_true and y_pred using the mask.

    mask: 1 for real residue, 0 for padding.
    """
    mask = np.asarray(mask).ravel().astype(bool)
    return np.asarray(y_true).ravel()[mask], np.asarray(y_pred).ravel()[mask]


def per_class_metrics(y_true, y_pred):
    """Per-class precision, recall, F1, and support for H (0), E (1), C (2)."""
    y_true = np.asarray(y_true).ravel()
    y_pred = np.asarray(y_pred).ravel()
    names = {0: "H", 1: "E", 2: "C"}
    out = {}
    for cid, cname in names.items():
        tp = int(np.sum((y_true == cid) & (y_pred == cid)))
        fp = int(np.sum((y_true != cid) & (y_pred == cid)))
        fn = int(np.sum((y_true == cid) & (y_pred != cid)))
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0
        out[cname] = {
            "precision": round(float(prec), 4),
            "recall": round(float(rec), 4),
            "f1": round(float(f1), 4),
            "support": int(tp + fn),
        }
    return out


def _segments(arr):
    """Return list of (label, start, end_exclusive) contiguous runs."""
    segs = []
    if len(arr) == 0:
        return segs
    cur, start = int(arr[0]), 0
    for i in range(1, len(arr)):
        v = int(arr[i])
        if v != cur:
            segs.append((cur, start, i))
            cur, start = v, i
    segs.append((cur, start, len(arr)))
    return segs


def sov_score_sequence(y_true, y_pred) -> float:
    """Segment Overlap (SOV99) score for one protein sequence (0..1)."""
    y_true = np.asarray(y_true).ravel()
    y_pred = np.asarray(y_pred).ravel()
    if len(y_true) == 0:
        return 0.0
    s_true = _segments(y_true)
    s_pred = _segments(y_pred)
    num = 0.0
    norm = 0.0
    for cls, t0, t1 in s_true:
        len_t = t1 - t0
        overlaps = []
        for pcls, p0, p1 in s_pred:
            if pcls != cls:
                continue
            ov = min(t1, p1) - max(t0, p0)
            if ov > 0:
                overlaps.append((ov, p0, p1))
        if not overlaps:
            norm += len_t
            continue
        for ov, p0, p1 in overlaps:
            len_p = p1 - p0
            maxov = max(t1, p1) - min(t0, p0)
            delta = min(maxov - ov, ov, len_t // 2, len_p // 2)
            num += ((ov + delta) / maxov) * len_t
            norm += len_t
    return float(num / norm) if norm > 0 else 0.0
