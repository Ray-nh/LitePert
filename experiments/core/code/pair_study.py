"""Re-pairing stress test. Training contains all 102 singles and 4/5 of 128 doublets.
This is a new combination task, not unseen targets or an independent cohort.
Only labels of eligible training doublets enter the fitter, including its inner tuning.
"""

from core_paths import require_run, RUN
from v2_assets import save_arrays, write_record
import datetime, sys, hashlib, json
from pathlib import Path
import numpy as np
from scipy.optimize import nnls
from scipy.spatial.distance import cdist
from v2_assets import O, P, T, sha, js

E = RUN / "evidence"
RAW = E / "pair_inputs.npz"
PRED = E / "pair_study.npz"
LOCK = T / "pair_freeze.json"
SEED = 2026320


def utc():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def data():
    log = js(T / "cold_norman.json")
    assert sha(T / "cold_norman.json") == js(T / "cold_complete.json")["logs"]["norman"]
    base = {}
    for j, r in enumerate(log["folds"]):
        p = E / "cold" / r["file"]
        assert sha(p) == r["sha256"]
        with np.load(p) as z:
            if j == 0:
                genes = z["output_genes"]
                ctrl = z["control_mean"]
            assert np.array_equal(genes, z["output_genes"]) and np.array_equal(ctrl, z["control_mean"])
            for c, v in zip(z["conditions"].tolist(), z["truth"]):
                assert c not in base
                base[c] = v
    singles = sorted(c for c in base if "+" not in c)
    pairs = sorted(c for c in base if "+" in c)
    assert len(singles) == 102 and len(pairs) == 128
    X = np.stack([base[g] for g in singles])
    Y = np.stack([base[g] for g in pairs])
    ids = np.array([[singles.index(g) for g in c.split("+")] for c in pairs])
    return (
        dict(
            singles=singles,
            conditions=pairs,
            single_means=X,
            truth=Y,
            control_mean=ctrl,
            output_genes=genes,
        ),
        ids,
    )


def assets():
    d, _ = data()
    desc = js(T / "feature_assets.json")
    assert sha(P / "similarity.npz") == desc["sha"]
    ix = [desc["mapping"][g] for g in d["singles"]]
    with np.load(P / "similarity.npz") as r:
        save_arrays(
            RAW, singles=d["singles"], **{k: r[k][np.ix_(ix, ix)] for k in ("pt", "go", "facts")}
        )


def protocol():
    return dict(
        code=sha(Path(__file__)),
        inputs=sha(RAW),
        cohort=sha(T / "cold_norman.json"),
        original_features=sha(T / "feature_assets.json"),
        seed=SEED,
        repeats=10,
        folds=5,
        inner=4,
        unit="Canonical doublet. All single responses are observed. Every held-out pair is absent in training.",
        task="Extension inspired by observed subgroup heterogeneity in MV. Control-only 1000-gene panel from the fivefold challenge, same public cells.",
        primary="Condition mean MSE of calibrated sum plus OOF-shrunk residual kernels (residual) vs calibrated sum (calibrated).",
        secondary="Compare all arms, delta Pearson and PDS. Equal repeat weights; PDS computed within each test fold.",
        residual="Blocked by pair in 4 inner folds; kernels on target identity, single profiles, and optional frozen functional features. No hyperparameter tuning on assessment.",
        arms=["mean", "additive", "calibrated", "functional", "residual", "no_function"],
    )


def norm(K):
    k = K - K.mean(0)[None, :] - K.mean(1)[:, None] + K.mean()
    z = 1 / np.sqrt(np.maximum(k.diagonal(), 1.0e-9))
    return k * z[None, :] * z[:, None]


def library(X, ctrl, ids):
    a, b = ids.T

    def sums(K):
        return norm(K[a[:, None], a] + K[a[:, None], b] + K[b[:, None], a] + K[b[:, None], b])

    def joint(K):
        return norm(K[a[:, None], a] * K[b[:, None], b] + K[a[:, None], b] * K[b[:, None], a])

    F0 = np.load(RAW)
    F = norm(0.5 * norm(F0["pt"]) + 0.4 * norm(F0["go"]) + 0.1 * norm(F0["facts"]))
    Z = X - ctrl
    G = norm(Z @ Z.T)
    H = 0.5 * G + 0.5 * F
    A = sums(np.eye(len(X)))
    # These features and normalizers depend only on measured singles and unlabeled identities.
    strength = np.linalg.norm(Z, axis=1)
    L = np.sort(strength[ids], axis=1)
    L = (L - L.mean(0)) / (L.std(0) + 1e-8)
    J = norm(np.exp(-0.5 * cdist(L, L, "sqeuclidean")))
    return {
        "id": A,
        "profile": sums(G),
        "profile_product": joint(G),
        "amplitude": J,
        "prior": sums(F),
        "prior_product": joint(F),
        "joint": joint(H),
        "hybrid": sums(H),
    }


def krr(K, fit, q, y, lam):
    return K[np.ix_(q, fit)] @ np.linalg.solve(K[np.ix_(fit, fit)] + lam * np.eye(len(fit)), y)


def parts(U, K, fit, q, y):
    x = U[fit]
    xc = x - x.mean(0)
    yc = y - y.mean(0)
    w = (xc * yc).sum() / ((xc**2).sum() + 0.01)
    b = y.mean(0) - w * x.mean(0)
    base = w * U[q] + b
    R = yc - w * xc
    cols = [krr(k, fit, q, R, lam) for k in K.values() for lam in (0.25, 2.0)]
    return base, np.stack(cols, axis=2)


def calibrate(A, B, sz):
    G = A[:sz, :sz]
    lam = 0.06 * np.trace(G) / sz + 1e-8
    J = np.linalg.cholesky(G + lam * np.eye(sz))
    w = nnls(J.T, np.linalg.solve(J, B[:sz]))[0]
    return w / max(1.0, w.sum() / 1.5)


def fit(U, K, train, q, Y, ctrl, seed):
    p = np.random.default_rng(seed).permutation(len(train))
    A = 0
    B = 0
    for j in range(4):
        f = np.concatenate([p[t::4] for t in range(4) if t != j])
        h = p[j::4]
        assert not set(f) & set(h) and len(f) + len(h) == len(train)
        base, feat = parts(U, K, train[f], train[h], Y[f])
        Z = feat.reshape(-1, feat.shape[-1])
        A = A + Z.T @ Z
        B = B + Z.T @ (Y[h] - base).ravel()
    pred, M = parts(U, K, train, q, Y)
    w = calibrate(A, B, 16)
    v = calibrate(A, B, 8)
    mean = Y.mean(0)
    fn = 0.5 * K["id"] + 0.35 * K["prior"] + 0.15 * K["prior_product"]
    return dict(
        mean=np.repeat(mean[None, :], len(q), axis=0),
        additive=U[q] - ctrl,
        calibrated=pred,
        functional=mean + krr(fn, train, q, Y - mean, 0.35),
        residual=pred + M @ w,
        no_function=pred + M[:, :, :8] @ v,
    ), dict(full=w.tolist(), no_function=v.tolist())


def run():
    assert js(LOCK)["design"] == protocol()
    source, idx = data()
    assert np.array_equal(np.load(RAW)["singles"], source["singles"])
    X = source["single_means"]
    y = source["truth"]
    ctl = source["control_mean"]
    U = X[idx].sum(1)
    K = library(X, ctl, idx)
    groups = np.full((10, len(idx)), -1, dtype=int)
    out = {k: np.full((10, *y.shape), np.nan) for k in protocol()["arms"]}
    rec = []
    for r in range(10):
        groups[r, np.random.default_rng(SEED + r).permutation(len(idx))] = np.arange(len(idx)) % 5
        for j in range(5):
            tr = np.flatnonzero(groups[r] != j)
            q = np.flatnonzero(groups[r] == j)
            assert not np.intersect1d(q, tr).size and len(tr) + len(q) == 128
            seed = SEED + 100 * r + j + 222
            pred, w = fit(U, K, tr, q, y[tr], ctl, seed)
            for k, z in pred.items():
                out[k][r, q] = z
            rec.append(
                dict(repeat=r, fold=j, inner_seed=seed, weights=w, n_train=len(tr), n_test=len(q))
            )
        print(utc(), r, "done", flush=True)
    assert all(np.isfinite(z).all() for z in out.values())
    save_arrays(PRED, **source, fold=groups, **out)
    write_record(
        T / "pair_complete.json",
        dict(
            utc=utc(),
            weights=rec,
            kernels=list(K),
            penalties=[0.25, 2.0],
            pred_sha=sha(PRED),
            freeze=sha(LOCK),
        ),
    )


if __name__ == "__main__":
    require_run()
    if sys.argv[1] == "freeze":
        assert not LOCK.exists()
        assets()
        write_record(LOCK, dict(utc=utc(), design=protocol()))
        print("LOCK", sha(LOCK))
    elif sys.argv[1] == "fit":
        assert not (T / "pair_complete.json").exists()
        run()
    else:
        raise ValueError("freeze or fit")
