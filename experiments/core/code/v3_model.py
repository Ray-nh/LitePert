"""Cross-fitted multi-view response regression. No assessment outcomes enter this module."""

from core_runtime import DEVICE, device_label
import os, itertools, math
import numpy as np
import torch
from scipy.optimize import nnls
from v2_assets import P, T, B, js, sha


def ten(x):
    return torch.as_tensor(x, dtype=torch.float64, device=DEVICE)


def normalize(K, idx):
    # Center the target feature map using training targets; then normalize rows.
    avg = K[:, idx].mean(1)
    C = K - avg[:, None] - avg[None, :] + avg[idx].mean()
    z = C.diagonal().clamp(min=1e-10).rsqrt()
    return C * z[:, None] * z[None, :]


def bank():
    desc = js(T / "feature_assets.json")
    assert sha(P / "similarity.npz") == desc["sha"]
    return desc["mapping"], {k: ten(v) for k, v in np.load(P / "similarity.npz").items()}


def flat_profile(c):
    c = c - c.mean(0, keepdim=True)
    c = c / (torch.linalg.vector_norm(c, dim=0, keepdim=True) + 1e-9)
    return c.T @ c


class Data:
    def __init__(self, kind, d, s, assets):
        self.seed = s
        self.kind = kind
        self.dataset = d
        module = kind == "module"
        assert kind in ("standard", "module")
        root = B / "data" / ("mechanism_v1" if module else "") / "processed" / d / f"seed{s}"
        run = (
            B
            / "results"
            / ("mechanism_v1" if module else "functional_prior_v1")
            / d
            / ("functional_reference" if module else "functional_true")
            / f"seed{s}"
        )
        self.root = root
        self.run = run
        meta = self.meta = js(root / "metadata.json")
        sp = self.sp = js(root / "split.json")
        info = js(run / "run.json")
        complete = js(run / "train_complete.json")
        assert info["run_signature"] == complete["run_signature"]
        self.signature = info["run_signature"]
        self.hashes = {}
        for n in ["train_targets.npz", "validation_predictions.npz", "run.json", "best_model.pt"]:
            val = sha(run / n)
            assert val == complete["artifact_sha256"][n]
            self.hashes[n] = val
        for n in [
            "split.json",
            "metadata.json",
            "control_expression.npy",
            "control_mean.npy",
            "train_idx.npy",
            "condition_ids.npy",
            "de_indices.json",
        ]:
            val = sha(root / n)
            assert val == info["data_sha256"][n]
            self.hashes[n] = val
        tr = dict(np.load(run / "train_targets.npz"))
        self.ctl = tr["control_mean"].astype("float64")
        assert np.array_equal(self.ctl, np.load(root / "control_mean.npy"))
        assert set(tr["condition_names"]) == set(sp["train"])
        assert set(tr["train_rows"].tolist()) == set(np.load(root / "train_idx.npy").tolist())
        keep = tr["condition_names"] != "ctrl"
        self.names = tr["condition_names"][keep].tolist()
        self.val = sorted(sp["val"])
        self.test = sorted(sp["test"])
        self.all = self.names + self.val + self.test
        self.n = len(self.names)
        self.y = ten(tr["condition_means"][keep])
        self.count = ten(tr["condition_counts"][keep])
        self.ids = meta["pert_gene_indices"]
        sets = [{tuple(sorted(self.ids[c])) for c in lst} for lst in (self.names, self.val, self.test)]
        assert all(not a & b for a, b in itertools.combinations(sets, 2))
        assert meta["hvg"]["fit_split"] == "train including controls"
        lookup, registry = assets
        targets = sorted({i for c in self.all for i in self.ids[c]})
        self.targets = targets
        self.target_idx = {g: i for i, g in enumerate(targets)}
        gpos = [lookup[meta["input_genes"][i]] for i in targets]
        assert len(gpos) == len(set(gpos))
        ix = torch.tensor(gpos, dtype=torch.long, device=DEVICE)
        Ks = {name: mat.index_select(0, ix).index_select(1, ix) for name, mat in registry.items()}
        ctrl = np.load(root / "control_expression.npy", mmap_mode="r")
        C = ten(np.ascontiguousarray(ctrl[:, targets]))
        Ks["ctrl"] = flat_profile(C)
        # Transcript prevalence and mean expression in control cells only.
        stats = torch.stack([C.mean(0).log1p(), (C > 0).double().mean(0), C.std(0).log1p()], 1)
        self.stat = stats
        self.Ks = Ks
        self.Z = np.zeros((len(self.all), len(targets)))
        self.mask = np.zeros((len(self.all), 1000), bool)
        for i, c in enumerate(self.all):
            for k in self.ids[c]:
                self.Z[i, self.target_idx[k]] = 1
                if k < 1000:
                    assert meta["input_genes"][k] == meta["output_genes"][k]
                    self.mask[i, k] = True
        assert (self.Z.sum(1) > 0).all()
        self.Zg = ten(self.Z)
        key = f"{kind}_{d}_{s}"
        f = P / (key + "_training_profile.npz")
        assert js(T / "v2_training_profiles.json")[key]["hash"] == sha(f)
        aux = dict(np.load(f))
        assert np.array_equal(aux["targets"], targets) and np.array_equal(
            aux["conditions"], tr["condition_names"]
        )
        self.resp = ten(aux["signal"][keep])

    def folds(self):
        # All conditions containing a held target are excluded from a fold's fit.
        # Paired-target query rows only enter the holdout once, assigned at random.
        rng = np.random.default_rng(20261212 + self.seed)
        z = self.Z[: self.n]
        gs = np.flatnonzero(z.sum(0) > 0)
        which = np.full(z.shape[1], -1, int)
        which[rng.permutation(gs)] = np.arange(len(gs)) % 4
        assign = np.array([which[rng.choice(np.flatnonzero(q))] for q in z])
        for fold in range(4):
            val = np.flatnonzero(assign == fold)
            fit = np.flatnonzero(z[:, which == fold].sum(1) == 0)
            assert len(val) and len(fit) > 12 and not np.intersect1d(fit, val).size
            assert (z[val][:, which == fold].sum(1) > 0).all()
            yield fit, val


def pred_family(data, fit, query):
    order = np.r_[fit, query]
    z = data.Zg[order]
    L = len(fit)
    unique = torch.where(z[:L].sum(0) > 0)[0]
    cmask = torch.as_tensor(data.mask[fit], device=DEVICE)
    y = data.y[fit]
    avg = y.masked_fill(cmask, 0).sum(0) / (~cmask).sum(0).clamp(min=1)
    residual = (y - avg).masked_fill(cmask, 0)
    x = z / z.sum(1, keepdim=True).sqrt()

    def expand(K):
        if len(data.targets) == len(data.all) and data.Z.sum() == len(data.all):
            ids = torch.argmax(z, 1)
            return K.index_select(0, ids).index_select(1, ids)
        return x @ K @ x.T

    K = {k: expand(normalize(v, unique)) for k, v in data.Ks.items()}
    pt, go, ft, co = [K[k] for k in ["pt", "go", "facts", "ctrl"]]
    st = data.stat
    s = (st - st[unique].mean(0)) / (st[unique].std(0) + 1e-6)
    s = x @ s
    stat = (-0.5 * torch.cdist(s, s).square()).exp()
    multi = bool(np.any(data.Z[fit].sum(1) > 1))
    ident = x @ x.T if multi else None
    # All candidate fits predict a deviation from the fold's training average.
    cov = (data.count[fit].median() / data.count[fit]).clamp(0.33, 3)

    def krr(k, l2, share=0, hetero=False):
        if share and multi:
            k = k + share * ident
        train = k[:L, :L].clone()
        train.diagonal().add_(l2 * (cov if hetero else 1.0))
        sol = torch.cholesky_solve(residual, torch.linalg.cholesky(train))
        return k[L:, :L] @ sol

    def local(k, temp):
        return (k[L:, :L] * temp).softmax(dim=1) @ residual

    combined = 0.65 * pt + 0.25 * go + 0.1 * ft
    main = 0.75 * pt + 0.25 * pt.square()
    pred = {}
    pred["genept"] = krr(main, 0.25)
    pred["function"] = krr(pt, 0.8, 0, True)
    pred["go"] = krr(go, 0.35, 0.5, True)
    pred["facts"] = krr(ft, 0.5, 0.5, True)
    pred["profile"] = krr(0.8 * co + 0.2 * stat, 0.65, 0.2, True)
    pred["abundance"] = krr(stat, 1.0, 0.15, True)
    pred["poly"] = krr(0.3 * pt + 0.45 * pt.square() + 0.25 * pt.pow(3), 0.1, 0.15, True)
    pred["neighbors"] = local(pt, 14.0)
    pred["local_go"] = local(go, 8.0)
    pred["consensus"] = krr(0.6 * combined + 0.25 * combined.square() + 0.15 * pt * go, 0.25, 0.35, True)
    # Resolve a response view using only the fit portion within each outer training set.
    expr = data.resp[fit]
    valid = (z[:L] == 0).double()
    means = (expr * valid).sum(0) / valid.sum(0).clamp(min=1.0)
    dx = (expr - means) * valid
    dx = dx * cov.rsqrt().unsqueeze(1)
    sigma = dx.square().sum(0).sqrt()
    dx = dx / sigma.clamp(min=1e-8)
    c = dx.T @ dx
    missing = (sigma < 1e-8).double()
    c = c + torch.diag(missing)
    resp = expand(c)
    pred["response"] = krr(resp, 1.0, 0.3, True)
    pred["absresponse"] = krr(resp.square(), 0.6, 0.3, True)
    pred["joint"] = krr(0.5 * combined + 0.25 * resp + 0.25 * resp.square(), 0.25, 0.25, True)
    pred["go2"] = krr(go.square(), 0.25, 0.15, True)
    pred["local_func"] = local(pt, 24.0)
    pred["local_structure"] = local(go, 16.0)
    pred["cross"] = krr(0.45 * go + 0.25 * co + 0.30 * resp.square(), 0.5, 0.5, True)
    if multi:
        pred["shared"] = krr(main, 0.25, 1.0)
        pred["idonly"] = krr(ident, 0.35)
        pred["compound"] = krr(0.8 * combined + 0.2 * combined.square(), 0.15, 2.5, True)
    return avg, pred


def self_adjust(data, fit, q):
    ii, jj = np.where(data.mask[fit])
    if not len(jj):
        return np.tile(data.ctl, (len(q), 1))
    X = np.column_stack([np.ones(len(jj)), data.ctl[jj]])
    vals = data.y[fit[ii], jj].cpu().numpy()
    coef = np.linalg.solve(X.T @ X + np.diag([1e-6, 1.0]), X.T @ vals)
    return np.maximum(0, coef[0] + data.ctl[None, :] * coef[1])


def fit_stack(data):
    # Per-split out-of-fold regression; frozen neural predictions are NOT training features.
    S = 0
    R = 0
    baseline = 0
    folds = []
    names = None
    for fit, query in data.folds():
        avg, pred = pred_family(data, fit, query)
        if names is None:
            names = list(pred)
        assert names == list(pred)
        X = torch.stack(list(pred.values()), 0)
        valid = torch.as_tensor(~data.mask[query], device=DEVICE)
        X = (X * valid).flatten(1)
        Y = ((data.y[query] - avg) * valid).flatten()
        S = S + X @ X.T
        R = R + X @ Y
        baseline = baseline + Y @ Y
        folds.append({"train": len(fit), "query": len(query), "heldout_idx": query.tolist()})
    assert sorted(k for f in folds for k in f["heldout_idx"]) == list(range(data.n))
    S = S.cpu().numpy()
    R = R.cpu().numpy()
    baseline = baseline.item()
    # Positive stacking with L2 prior on coefficients. Avoid unconstrained extrapolation.
    prior = np.zeros(len(names))
    prior[names.index("genept")] = 0.4
    prior[names.index("consensus")] = 0.4
    prior[names.index("function")] = 0.2
    penalty = 0.035 * max(np.trace(S) / len(names), 1e-9)
    J = np.linalg.cholesky(S + np.eye(len(names)) * penalty)
    coef = nnls(J.T, np.linalg.solve(J, R + penalty * prior))[0]
    coef = coef / max(1.0, coef.sum() / 1.6)
    obj = lambda v: float((v @ S @ v - 2 * v @ R + baseline) / baseline)
    return dict(
        weights=dict(zip(names, coef.tolist())),
        folds=folds,
        penalty=penalty,
        relative_oof_residual=obj(coef),
        base_oof_residual=obj(np.eye(len(names))[0]),
        single_loss={k: obj(v) for k, v in zip(names, np.eye(len(names)))},
    )


def forward(data, model, query):
    fit = np.arange(data.n)
    avg, library = pred_family(data, fit, query)
    co = model["weights"]
    summed = sum(library[k] * float(w) for k, w in co.items())
    fix = self_adjust(data, fit, query)

    def pack(x):
        return np.where(data.mask[query], fix, (avg + x).cpu().numpy())

    result = {k: pack(v) for k, v in library.items()}
    result["stack"] = pack(summed)
    result["expanded"] = pack(1.25 * summed)
    result["no_go"] = pack(
        sum(
            library[k] * float(w)
            for k, w in co.items()
            if k
            not in (
                "go",
                "facts",
                "local_go",
                "consensus",
                "compound",
                "go2",
                "local_structure",
                "joint",
                "cross",
            )
        )
    )
    assert all(np.isfinite(v).all() for v in result.values())
    return result
