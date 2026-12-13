"""Condition-macro metrics on pseudobulk expression (no hidden scaling)."""

from __future__ import annotations

import numpy as np
from scipy.spatial.distance import cdist


def pearson_rows(x, y):
    x, y = np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64)
    if x.shape != y.shape or x.ndim < 1 or x.shape[-1] == 0:
        raise ValueError("Pearson inputs must have equal nonempty gene dimensions")
    x = x - x.mean(axis=-1, keepdims=True)
    y = y - y.mean(axis=-1, keepdims=True)
    denom = np.linalg.norm(x, axis=-1) * np.linalg.norm(y, axis=-1)
    # Undefined correlations are explicit NaN, never silently treated as success.
    return np.divide((x * y).sum(-1), denom, out=np.full(denom.shape, np.nan), where=denom > 1e-12)


def discrimination_scores(pred, truth):
    """Arc PDS = 1 - (midrank - 1)/N using L1 distances among test conditions."""
    pred, truth = np.asarray(pred, dtype=np.float64), np.asarray(truth, dtype=np.float64)
    if pred.shape != truth.shape or pred.ndim != 2 or min(pred.shape) == 0:
        raise ValueError("PDS inputs must be matching nonempty [conditions, genes] arrays")
    if not np.isfinite(pred).all() or not np.isfinite(truth).all():
        raise ValueError("Nonfinite PDS inputs")
    dist = cdist(pred, truth, metric="cityblock")
    correct = np.diag(dist)[:, None]
    lower = (dist < correct).sum(axis=1)
    equal = (dist == correct).sum(axis=1)
    return 1.0 - (lower + (equal - 1) / 2.0) / len(dist)


def evaluate_pseudobulk(pred, truth, control, conditions, de_indices, subgroup=None):
    pred, truth, control = [np.asarray(v, dtype=np.float64) for v in (pred, truth, control)]
    if (
        pred.shape != truth.shape
        or pred.ndim != 2
        or len(pred) != len(conditions)
        or min(pred.shape) == 0
    ):
        raise ValueError("Prediction, truth and condition dimensions disagree")
    if len(set(conditions)) != len(conditions):
        raise ValueError("Condition names must be unique")
    if control.shape != (pred.shape[1],):
        raise ValueError("Control must contain one mean expression per output gene")
    if not np.isfinite(pred).all() or not np.isfinite(truth).all():
        raise ValueError("Nonfinite predictions/truth")
    if not np.isfinite(control).all():
        raise ValueError("Nonfinite control expression")
    per = {
        "mse": ((pred - truth) ** 2).mean(1),
        "pearson": pearson_rows(pred, truth),
        "delta_pearson": pearson_rows(pred - control, truth - control),
        "pds": discrimination_scores(pred - control, truth - control),
    }
    de_mse, de_delta, de_corr = [], [], []
    for i, condition in enumerate(conditions):
        if condition not in de_indices:
            raise ValueError(f"Missing DE indices for {condition}")
        idx = np.asarray(de_indices[condition])
        if idx.ndim != 1 or len(idx) != 20 or len(np.unique(idx)) != 20:
            raise ValueError(f"Expected exactly 20 distinct DE genes for {condition}")
        if not np.issubdtype(idx.dtype, np.integer) or np.any(idx < 0) or np.any(idx >= pred.shape[1]):
            raise ValueError(f"DE indices out of range or noninteger for {condition}")
        de_mse.append(np.mean((pred[i, idx] - truth[i, idx]) ** 2))
        de_delta.append(pearson_rows(pred[i, idx] - control[idx], truth[i, idx] - control[idx]))
        de_corr.append(pearson_rows(pred[i, idx], truth[i, idx]))
    per.update(
        de20_mse=np.asarray(de_mse),
        de20_delta_pearson=np.asarray(de_delta),
        de20_pearson=np.asarray(de_corr),
    )

    def summary(indices):
        return {
            key: float(np.nanmean(value[indices])) if np.isfinite(value[indices]).any() else None
            for key, value in per.items()
        }

    result = {
        "n_conditions": len(conditions),
        "n_genes": pred.shape[1],
        "metrics": summary(np.arange(len(pred))),
        "undefined_counts": {k: int((~np.isfinite(v)).sum()) for k, v in per.items()},
        "per_condition": {
            c: {k: float(v[i]) if np.isfinite(v[i]) else None for k, v in per.items()}
            for i, c in enumerate(conditions)
        },
    }
    if subgroup:
        result["subgroups"] = {}
        for group, members in subgroup.items():
            idx = np.array([i for i, c in enumerate(conditions) if c in members], dtype=int)
            if len(idx):
                result["subgroups"][group] = {"n_conditions": len(idx), **summary(idx)}
    return result
