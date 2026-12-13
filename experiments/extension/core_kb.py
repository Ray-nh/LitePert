"""Add explicit annotation views to the same 18 main-task splits.
Outputs contain val/test predictions but no test measurements.
"""

import knowledge_test as kt
from knowledge_test import vm, rk, torch, np, nnls, js, dump, ten
from external_prepare import W, ROOT, T, V, digest, utc
from core_runtime import DEVICE
from v2_train import jobs
from pathlib import Path
import sys, time

LOCK = T / "core_kb_freeze.json"
SOURCE = ROOT / "data/functional_prior_v1/target_bank.npz"
ARMS = ["complete", "no_arena", "placebo"]


def protocol():
    return dict(
        code=digest(Path(__file__)),
        kb=digest(kt.LOCK),
        features=digest(V / "tables/feature_assets.json"),
        previous=digest(V / "tables/mv_freeze.json"),
        basis=digest(SOURCE),
        arms=ARMS,
        inputs="Canonical GenePT symbols retain the exact previous vectors and alias lookup. Compute GO labels, prose, MiniLM and TFIDF from five reference files. Known names form a fixed transductive vocabulary; no outcome or QA data in it.",
        training="All original splits and controls. Four target-blocked OOF folds within each train set. Stack by nonnegative ridge, plus the same rank model. For pairs, new kernels use the normalized sum of target maps. Same training-only self-coordinate calibration. Placebo shifts all 5 annotation resources together through a random derangement, keeping all else unchanged.",
        primary="Estimate explicit knowledge contribution in the regression head. Full mean of stack and rank vs refit without all explicit annotation features; no neural/anchor in this contrast. Report pooled MSE ratio across equally weighted datasets and seeds separately for standard and module splits.",
        secondary="Transfer of this change to MV at fixed weights. For Adamson/RPE1 mix neural 0.1 with KB head 0.9. Norman uses 0.5 and 0.5 with original MV combination anchor kept at 0.65 on pairs. Also equal average of original MV and this extension. Evaluate all arms including placebo, no winner selection. Report delta Pearson, PDS and DE20 scores.",
        scope="Exploratory reuse of the 18 splits and the known main results, informed by the unmatched K562 experiment. Not an independent validation of the chosen method. Freeze before creating the new forecasts.",
    )


def assets():
    old = js(V / "tables/feature_assets.json")
    assert old["files"]["data/functional_prior_v1/target_bank.npz"] == digest(SOURCE)
    with np.load(SOURCE) as bank:
        names = bank["canonical_symbols"].tolist()
        pt = bank["normalized_vectors"].astype("float64")
    assert len(names) == len(set(names)) == old["n"]
    keys, counts = kt.annotation_kernels(names)
    keys["pt"] = pt @ pt.T
    assert np.allclose(np.diag(keys["pt"]), 1.0, atol=5.0e-6)
    return (old["mapping"], {n: ten(K) for n, K in keys.items()}), {
        k: int(z.sum()) for k, z in counts.items()
    }


def family(d, fit, q):
    ref, p = vm.pred_family(d, fit, q)
    order = np.r_[fit, q]
    n = len(fit)
    z = d.Zg[order]
    ids = torch.where(z[:n].sum(0) > 0)[0]
    x = z / z.sum(1, keepdim=True).sqrt()

    def view(k):
        G = vm.normalize(d.Ks[k], ids)
        return x @ G @ x.T

    y = (d.y[fit] - ref).masked_fill(torch.as_tensor(d.mask[fit], device=DEVICE), 0.0)

    def fit_krr(K, r):
        a = K[:n, :n].clone()
        a.diagonal().add_(r * (d.count[fit].median() / d.count[fit]).clamp(0.33, 3))
        return K[n:, :n] @ torch.cholesky_solve(y, torch.linalg.cholesky(a))

    lex, ft, pt, go = [view(k) for k in ["lex", "facts", "pt", "go"]]
    p.update(
        lex=fit_krr(lex, 0.5),
        text_sq=fit_krr(0.4 * ft + 0.6 * ft.square(), 0.25),
        lex_norm=fit_krr(0.5 * lex + 0.5 * lex.square(), 0.18),
        arena_mix=fit_krr(0.35 * go + 0.3 * lex + 0.2 * ft + 0.15 * go * ft, 0.35),
        arena_pt=fit_krr(0.25 * pt + 0.20 * go + 0.15 * lex + 0.25 * ft + 0.15 * go * pt, 0.2),
    )
    for k in ("go_F", "go_P", "go_C"):
        p[k] = fit_krr(view(k), 0.55)
    return ref, p


def fit_one(d, arm, base):
    d.Ks = base.copy()
    perm = None
    if arm == "placebo":
        ids = np.random.default_rng(110143 + d.seed).permutation(len(d.targets))
        perm = np.empty_like(ids)
        perm[ids] = np.roll(ids, 1)
        assert np.all(perm != np.arange(len(ids)))
        ix = torch.as_tensor(perm, device=DEVICE)
        for k in set(d.Ks) - {"ctrl", "pt"}:
            d.Ks[k] = d.Ks[k].index_select(0, ix).index_select(1, ix)
    rows = []
    S = 0
    R = 0
    names = None
    folds = []
    for fit, q in d.folds():
        avg, p = family(d, fit, q)
        order = kt.select(p, "no_arena" if arm == "no_arena" else "complete")
        if "compound" in order and arm == "no_arena":
            order.remove("compound")
        if names is None:
            names = order
        assert order == names
        if arm == "no_arena":
            assert set(order) <= set(
                "genept function profile abundance poly neighbors response absresponse local_func shared idonly".split()
            )
        mask = torch.as_tensor(d.mask[q], device=DEVICE)
        ref = torch.where(mask, ten(vm.self_adjust(d, fit, q)), avg[None, :])
        X = torch.stack([p[k].masked_fill(mask, 0.0) for k in order], dim=-1)
        rows.append((ref, X, d.y[q]))
        Z = X.flatten(0, 1)
        S = S + Z.T @ Z
        R = R + Z.T @ (d.y[q] - ref).ravel()
        assert (d.Z[q][:, d.Z[fit].sum(0) == 0].sum(1) > 0).all()
        folds.append(dict(fit=fit.tolist(), query=q.tolist()))
    S = S.cpu().numpy()
    R = R.cpu().numpy()
    pri = np.array([dict(genept=0.4, consensus=0.4, function=0.2).get(k, 0.0) for k in order])
    reg = 0.035 * max(np.trace(S) / len(order), 1e-9)
    F = np.linalg.cholesky(S + reg * np.eye(len(order)))
    coef = nnls(F.T, np.linalg.solve(F, R + reg * pri))[0]
    coef = coef / max(1.0, coef.sum() / 1.6)
    model = {"weights": dict(zip(order, coef.tolist()))}
    rank = rk.train(d, rows, order, model)
    fit = np.arange(d.n)
    q = np.arange(d.n, len(d.all))
    avg, p = family(d, fit, q)
    fix = vm.self_adjust(d, fit, q)

    def forecast(m):
        return np.where(
            d.mask[q], fix, (avg + sum(p[k] * v for k, v in m["weights"].items())).cpu().numpy()
        )

    stack = forecast(model)
    r = forecast(rank)
    assert np.isfinite(stack).all() and np.isfinite(r).all()
    hist = dict(
        stack=model, rank=rank, folds=folds, permutation=perm.tolist() if perm is not None else None
    )
    return stack, r, hist


def run():
    assert js(LOCK)["plan"] == protocol() and js(kt.LOCK)["plan"] == kt.protocol()
    torch.manual_seed(kt.SEED)
    torch.set_num_threads(3)
    resources, info = assets()
    print("COVERAGE", info, flush=True)
    out = W / "evidence" / "core"
    out.mkdir(exist_ok=True)
    result = {}
    for kind, d, s, key in jobs():
        meta = T / f"core_kb_{key}.json"
        file = out / f"{key}.npz"
        if meta.exists():
            assert js(meta)["forecast"] == digest(file) and js(meta)["lock"] == digest(LOCK)
        else:
            start = time.perf_counter()
            data = vm.Data(kind, d, s, resources)
            ks = data.Ks.copy()
            fit = {}
            outputs = {"conditions": data.all[data.n :]}
            for arm in ARMS:
                a, r, m = fit_one(data, arm, ks)
                fit[arm] = m
                if arm == "complete":
                    outputs.update(stack=a, rank=r)
                else:
                    outputs[arm] = 0.5 * (a + r)
            np.savez(file, **outputs)
            dump(
                meta,
                dict(
                    forecast=digest(file),
                    lock=digest(LOCK),
                    utc=utc(),
                    models=fit,
                    inputs=data.hashes,
                    train=data.names,
                    targets=data.targets,
                    validation=data.val,
                    test=data.test,
                    elapsed=time.perf_counter() - start,
                ),
            )
            print(utc(), key, round(time.perf_counter() - start, 2), flush=True)
        result[key] = digest(meta)
    dump(
        T / "core_kb_complete.json",
        dict(lock=digest(LOCK), utc=utc(), coverage=info, results=result),
    )
    print("CORE_KB_DONE", flush=True)


if __name__ == "__main__":
    from layout import prepare_outputs

    prepare_outputs()
    if sys.argv[1] == "freeze":
        assert not LOCK.exists()
        dump(LOCK, dict(utc=utc(), plan=protocol()))
        print("CORE_LOCK", digest(LOCK))
    elif sys.argv[1] == "fit":
        assert not (T / "core_kb_complete.json").exists()
        run()
    else:
        raise ValueError("freeze or fit")
