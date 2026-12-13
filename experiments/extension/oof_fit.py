"""Shared training-only estimator used by the crossed and reverse runs."""

import numpy as np
from scipy.optimize import nnls
import torch
import knowledge_test as kt
import v3_model as vm
from v3_model import ten
from core_runtime import DEVICE
import v4_train as rk


def fit_predict(data, arm):
    order = None
    rows = []
    folds = []
    S = 0
    R = 0
    for fit, q in data.folds():
        avg, ex = kt.family(data, fit, q)
        names = kt.select(ex, arm)
        if order is None:
            order = names
        assert order == names
        mask = torch.as_tensor(data.mask[q], device=DEVICE)
        ref = torch.where(mask, ten(vm.self_adjust(data, fit, q)), avg[None, :])
        X = torch.stack([ex[k].masked_fill(mask, 0.0) for k in order], dim=-1)
        rows.append((ref, X, data.y[q]))
        Z = X.flatten(0, 1)
        S = S + Z.T @ Z
        R = R + Z.T @ (data.y[q] - ref).ravel()
        folds.append(dict(fit=fit.tolist(), val=q.tolist()))
    S = S.cpu().numpy()
    R = R.cpu().numpy()
    pri = np.array([dict(genept=0.4, consensus=0.4, function=0.2).get(k, 0.0) for k in order])
    reg = 0.035 * max(np.trace(S) / len(order), 1.0e-9)
    F = np.linalg.cholesky(S + reg * np.eye(len(order)))
    coef = nnls(F.T, np.linalg.solve(F, R + reg * pri))[0]
    coef = coef / max(1.0, coef.sum() / 1.6)
    base = {"weights": dict(zip(order, coef.tolist()))}
    fitted = rk.train(data, rows, order, base)
    fit = np.arange(data.n)
    q = np.arange(data.n, len(data.targets))
    avg, ex = kt.family(data, fit, q)
    fix = vm.self_adjust(data, fit, q)

    def pred(model):
        return np.where(
            data.mask[q],
            fix,
            (avg + sum(ex[k] * v for k, v in model["weights"].items())).cpu().numpy(),
        )

    stack = pred(base)
    rank = pred(fitted)
    direct = np.where(data.mask[q], fix, (avg + ex["genept"]).cpu().numpy())
    return 0.5 * (stack + rank), stack, rank, direct, dict(stack=base, rank=fitted, folds=folds)
