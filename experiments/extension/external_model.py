"""Matched-target cross-cell regression. Neural outputs are not used in fitting.
Three comparisons share the exact same training and testing rows.
"""

import sys, time
from pathlib import Path
import numpy as np
from layout import W, TMP, HERE, CORE_CODE


from external_prepare import digest, utc, T, SEED
from core_runtime import DEVICE
import torch
import v3_model as m
import v4_train as rk
from v3_model import Data, ten, flat_profile
from v2_assets import js, dump

FAMILY = m.pred_family
LOCK = T / "external_model_freeze.json"
DESIGN = T / "external_plan.json"
NAMES = ["base", "transfer", "shuffle"]
BUDGETS = {"all": 1.0, "30": 0.3, "10": 0.1}


def signature():
    src = js(T / "external_source.json")
    conf = js(DESIGN)
    assert digest(T / "external_source.json") == conf["source_hash"]
    assert conf["neural_code"] == digest(HERE / "external_neural.py")
    assert src["sha256"]["data"] == digest(TMP / "dataset.npz")
    return dict(
        plan=digest(DESIGN),
        data=src["sha256"]["data"],
        script=digest(Path(__file__)),
        source_models={
            f: digest(CORE_CODE / f) for f in ["v2_assets.py", "v3_model.py", "v4_train.py"]
        },
        arms=NAMES,
        budgets=BUDGETS,
        shuffle_seed=501121,
        neural_fraction=0.1,
        regressor_fraction=0.9,
        description="Training-fold normalization. Identical estimation in all arms. External RPE1 features add response kernels, raw aligned residuals, and supervised slopes. Shuffled source is a fixed random cycle of the same rows.",
    )


def extended(data, fit, q):
    avg, out = FAMILY(data, fit, q)
    if data.source is None:
        return avg, out
    order = np.r_[fit, q]
    L = len(fit)
    mask = torch.as_tensor(data.mask[fit], device=DEVICE)
    R = (data.y[fit] - avg).masked_fill(mask, 0.0)
    S = data.source[order]
    S = S - S[:L].mean(0, keepdim=True)

    def K(X):
        C = X / torch.linalg.vector_norm(X, dim=1, keepdim=True).clamp_min(1.0e-10)
        return C @ C.T

    def solve(kernel, ridge):
        gram = kernel[:L, :L].clone()
        ratio = (data.count[fit].median() / data.count[fit]).clamp(0.33, 3)
        gram.diagonal().add_(ridge * ratio)
        return kernel[L:, :L] @ torch.cholesky_solve(R, torch.linalg.cholesky(gram))

    linear = K(S)
    sd = S[:L].square().mean(0).sqrt()
    norm = K(S / (sd + 0.035))
    unscaled = S @ S.T
    unscaled = unscaled / (unscaled.diagonal()[:L].mean() + 1.0e-9)
    out["external_lin"] = solve(linear, 0.4)
    out["external_amp"] = solve(unscaled, 0.35)
    out["external_std"] = solve(norm, 0.65)
    out["external_poly"] = solve(0.55 * linear + 0.45 * linear.square(), 0.4)
    out["external_local"] = (linear[L:, :L] * 13.0).softmax(1) @ R
    pt = m.normalize(data.Ks["pt"], torch.as_tensor(fit, device=DEVICE))[order][:, order]
    go = m.normalize(data.Ks["go"], torch.as_tensor(fit, device=DEVICE))[order][:, order]
    out["external_cross"] = solve(0.35 * linear + 0.35 * go + 0.15 * pt + 0.15 * linear * go, 0.25)
    U = data.aligned[order]
    U = U - U[:L].mean(0, keepdim=True)
    out["external_direct"] = U[L:]
    # Coordinate slopes from training pairs only. The ridge scale uses shared coordinates.
    ss = U[:L].square().sum(0)
    penalty = 0.35 * ss[ss > 1e-12].median()
    slope = (U[:L] * R).sum(0) / (ss + penalty).clamp_min(1.0e-10)
    out["external_slope"] = U[L:] * slope[None, :]
    return avg, out


def make(z, prior, f, train, test, src_idx):
    d = object.__new__(Data)
    d.seed = SEED + f
    d.n = len(train)
    active = np.r_[train, test]
    d.targets = z["targets"][active].tolist()
    d.all = d.targets
    d.Z = np.eye(len(active))
    d.Zg = ten(d.Z)
    d.mask = z["mask"][active]
    d.ctl = z["control_mean"]
    d.y = ten(z["truth"][train])
    d.count = ten(z["count"][train])
    d.resp = ten(z["resp"][train][:, active])
    pos = torch.as_tensor(z["bank_ix"][active], device=DEVICE)
    d.Ks = {k: v.index_select(0, pos).index_select(1, pos) for k, v in prior.items()}
    cx = ten(z["xctrl"][:, z["target_loc"][active]].copy())
    d.Ks["ctrl"] = flat_profile(cx)
    d.stat = torch.stack([cx.mean(0).log1p(), (cx > 0).double().mean(0), cx.std(0).log1p()], 1)
    d.source = None
    if src_idx is not None:
        ids = src_idx[active]
        d.source = ten(z["source_delta"][ids])
        d.aligned = ten(z["source_panel"][ids])
    return d


def run():
    source = signature()
    assert js(LOCK)["protocol"] == source
    torch.set_num_threads(4)
    torch.manual_seed(SEED)
    m.pred_family = rk.pred_family = extended
    with np.load(TMP / "dataset.npz") as inp:
        z = {k: inp[k] for k in inp.files if k not in ("cell_y", "cell_label", "genept")}
    _, prior = m.bank()
    ix = np.arange(843)
    sh = np.random.default_rng(501121).permutation(ix)
    placebo = np.empty_like(ix)
    placebo[sh] = np.roll(sh, 1)
    assert (placebo != ix).all()
    print(utc(), "start", flush=True)
    allmeta = {}
    for f in range(5):
        folds = z["fold"][f]
        test = np.flatnonzero(folds == 2)
        tr = np.flatnonzero(folds == 0)
        tr = tr[np.argsort(z["train_rank"][f, tr])]
        for budget, frac in BUDGETS.items():
            start = time.perf_counter()
            fit = np.sort(tr[: int(len(tr) * frac)])
            assert (folds[fit] == 0).all()
            key = f"{f}_{budget}"
            rec = T / ("transfer_" + key + ".json")
            dest = W / "evidence" / ("transfer_" + key + ".npz")
            if rec.exists():
                record = js(rec)
                assert record["lock"] == digest(LOCK) and digest(dest) == record["prediction"]
                allmeta[key] = digest(rec)
                continue
            hist = {}
            pred = {"mean": np.repeat(z["truth"][fit].mean(0)[None, :], len(test), axis=0)}
            for mode, names in zip(NAMES, [None, ix, placebo]):
                data = make(z, prior, f, fit, test, names)
                q = np.arange(data.n, len(data.all))
                model = m.fit_stack(data)
                rows, order = rk.compose(data, model)
                rank = rk.train(data, rows, order, model)
                history = dict(development=model, ranking=rank)
                first = m.forward(data, model, q)
                second = m.forward(data, rank, q)
                if mode == "base":
                    pred["genept"] = first["genept"]
                else:
                    assert np.allclose(first["genept"], pred["genept"], atol=1e-10, rtol=0)
                pred[mode + "_stack"] = first["stack"]
                pred[mode + "_rank"] = second["stack"]
                hist[mode] = history
                del rows, first, second, data
            if budget == "all":
                pred["source_raw"] = z["source_panel"][test] + z["control_mean"]
                pred["control"] = np.broadcast_to(z["control_mean"], pred["mean"].shape)
            assert all(np.isfinite(v).all() for v in pred.values())
            np.savez(dest, train=fit, test=test, source_permutation=placebo, **pred)
            recdata = dict(
                utc=utc(),
                fold=f,
                budget=budget,
                lock=digest(LOCK),
                prediction=digest(dest),
                models=hist,
                n_fit=len(fit),
                n_test=len(test),
                time_s=time.perf_counter() - start,
            )
            dump(rec, recdata)
            allmeta[key] = digest(rec)
            print(utc(), key, len(fit), len(test), round(recdata["time_s"], 2), flush=True)
    dump(T / "transfer_complete.json", dict(utc=utc(), lock=digest(LOCK), runs=allmeta))
    print("TRANSFER_DONE")


if __name__ == "__main__":
    from layout import prepare_outputs

    prepare_outputs()
    if sys.argv[1] == "freeze":
        assert not LOCK.exists()
        dump(LOCK, dict(utc=utc(), protocol=signature()))
        print("FROZEN", digest(LOCK))
    elif sys.argv[1] == "fit":
        run()
    else:
        raise ValueError("freeze or fit")
