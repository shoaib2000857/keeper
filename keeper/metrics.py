"""Detection-quality and selective-prediction metrics.

An assurance layer must quantify its own performance; "it seemed to catch
the weird inputs" is not evidence. Standard OOD metrics:

  * AUROC       — probability a random OOD input scores higher than a random
                  ID input. 0.5 = useless, 1.0 = perfect separation.
  * FPR@95TPR   — fraction of trusted traffic falsely flagged when the
                  detector is tuned to catch 95% of OOD. This is the metric
                  operators feel: it is the nuisance-abort rate.
  * Selective accuracy — accuracy of the wrapped model on the traffic the
                  guard actually served vs. on everything. A working envelope
                  should raise served accuracy above unguarded accuracy.
"""

from __future__ import annotations

import numpy as np


def auroc(scores_id: np.ndarray, scores_ood: np.ndarray) -> float:
    """Rank-based AUROC (Mann-Whitney U), no sklearn dependency needed."""
    s_id = np.asarray(scores_id, dtype=np.float64)
    s_ood = np.asarray(scores_ood, dtype=np.float64)
    combined = np.concatenate([s_id, s_ood])
    ranks = np.empty(len(combined))
    order = np.argsort(combined, kind="mergesort")
    sorted_vals = combined[order]
    # average ranks for ties
    i = 0
    while i < len(sorted_vals):
        j = i
        while j + 1 < len(sorted_vals) and sorted_vals[j + 1] == sorted_vals[i]:
            j += 1
        ranks[order[i : j + 1]] = (i + j) / 2.0 + 1.0
        i = j + 1
    r_ood = ranks[len(s_id):].sum()
    n_id, n_ood = len(s_id), len(s_ood)
    u = r_ood - n_ood * (n_ood + 1) / 2.0
    return float(u / (n_id * n_ood))


def fpr_at_tpr(scores_id: np.ndarray, scores_ood: np.ndarray, tpr: float = 0.95) -> float:
    """False-positive rate on ID traffic at the threshold catching `tpr` of OOD."""
    thresh = np.quantile(np.asarray(scores_ood, dtype=np.float64), 1.0 - tpr)
    return float(np.mean(np.asarray(scores_id, dtype=np.float64) >= thresh))


def selective_accuracy(y_true, y_pred, served_mask) -> dict:
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    served_mask = np.asarray(served_mask, dtype=bool)
    overall = float(np.mean(y_true == y_pred)) if len(y_true) else float("nan")
    if served_mask.sum() == 0:
        served = float("nan")
    else:
        served = float(np.mean(y_true[served_mask] == y_pred[served_mask]))
    return {
        "coverage": float(served_mask.mean()) if len(served_mask) else 0.0,
        "accuracy_unguarded": overall,
        "accuracy_served": served,
    }
