"""Per-class metrics for zero-shot multi-label evaluation.

OpenEye is trained with sigmoid BCE, so zero-shot scores are per-class sigmoid
probabilities. Each output column is scored independently: AUROC, AUPRC, the best-F1
operating point (and accuracy / sensitivity / specificity at that threshold). Columns whose
masked labels are degenerate (single class) are skipped (reported as NaN).
"""

from typing import List

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    auc,
    confusion_matrix,
    precision_recall_curve,
    recall_score,
    roc_auc_score,
)


def _masked(gt_col, pred_col):
    """Drop entries flagged unknown (-100); returns (y, score) or None if degenerate."""
    mask = gt_col != -100
    y, s = gt_col[mask], pred_col[mask]
    if y.size == 0 or len(np.unique(y)) < 2:
        return None
    return y, s


def per_class_panel(gt: np.ndarray, pred: np.ndarray, column_names: List[str]):
    """Return (per-column rows, summary-of-averages) over the output columns."""
    rows = []
    for i, name in enumerate(column_names):
        ys = _masked(gt[:, i], pred[:, i])
        if ys is None:
            rows.append({"Class": name, "AUCROC": float("nan"), "AUCPR": float("nan"),
                         "F1": float("nan"), "Acc": float("nan"), "Sensitivity": float("nan"),
                         "Specificity": float("nan"), "Threshold": float("nan")})
            continue
        y, s = ys
        precision, recall, thr = precision_recall_curve(y, s)
        f1 = np.divide(2 * precision * recall, precision + recall,
                       out=np.zeros_like(precision), where=(precision + recall) != 0)
        best = int(np.argmax(f1))
        threshold = float(thr[best]) if best < len(thr) else 0.5
        pred_bin = s > threshold
        tn, fp, fn, tp = confusion_matrix(y, pred_bin, labels=[0, 1]).ravel()
        rows.append({
            "Class": name,
            "AUCROC": float(roc_auc_score(y, s)),
            "AUCPR": float(auc(recall, precision)),
            "F1": float(f1[best]),
            "Acc": float(accuracy_score(y, pred_bin)),
            "Sensitivity": float(recall_score(y, pred_bin, zero_division=0)),
            "Specificity": float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0,
            "Threshold": threshold,
        })

    keys = ["AUCROC", "AUCPR", "F1", "Acc", "Sensitivity", "Specificity"]
    summary = {k: float(np.nanmean([r[k] for r in rows])) for k in keys}
    return rows, summary
