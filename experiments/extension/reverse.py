"""Directional replication on the RPE1 side of the same public study family.
No joined predictions in the two directions: in each direction the source is a real extra input.
"""

from pathlib import Path
import sys, time
import numpy as np, torch
import core_kb as c
import external_model as e
import knowledge_test as k
import oof_fit as s
import twofactor as a
from external_prepare import W, T, ROOT, TMP, digest, utc, load_raw, column_lookup, controls, means
from core_runtime import DEVICE
from v2_assets import dump, js

LOCK = T / "reverse_freeze.json"
OUT = W / "evidence" / "reverse"
SEED = 20261214
ARMS = {**a.ARMS, "wrong_reference": ["complete", 2]}


def design():
    src = js(T / "external_source.json")
    return dict(
        fit_script=digest(Path(__file__)),
        matched=digest(a.LOCK),
        kb=digest(k.LOCK),
        source=digest(T / "external_source.json"),
        index=src["sha256"]["index"],
        raw=[src["sha256"][q] for q in ["h5ad", "source_h5ad"]],
        arms=ARMS,
        seed=SEED,
        paired="RPE1 is the outcome, K562 is optional source. Exactly 843 shared targets and identical 5 test folds, reserved validation and nested fitting subsets. RPE1 control-only variable panel by var/(mu+0.05), 1000 unique symbols. Same five-file + alias-resolved baseline, OOF weights and 2x2 heads as the forward factorial experiment. A fixed K562 derangement tests target specificity.",
        unmatched="All 843 shared RPE1 targets train; test on all remaining 691 RPE1 targets. No K562 expression prior. Repeat unmatched K562 249 task using the same direct-name lookup, 5 sources, control-selected panel, cell count weighting and unmodified 4-fold fitter. One wrong-annotation derangement; no permutation p value.",
        registry="The raw 1543-symbol study differs from the GEARS registry of 1534. Follow exactly the same 1534-symbol registry used in the forward protocol. Report the 9 symbols and 1310 cells in the published filter with overlap flags. Sensitivity excludes five shared raw targets from the K562 unmatched 249, giving 244 with no exact RPE1 raw match. Same predictions; PDS reranked among these 244.",
        primary="Relative mean target MSE reduction in reverse transfer (both against annotation, full data) and in unmatched RPE1 (complete vs no_arena). Two paired 97.5% percentile intervals for the two primary comparisons; all other intervals 95%, 10000 target replicates.",
        secondary="Other edges, negative controls, 10 and 30 percent nested subsets, delta Pearson and PDS, MSE excluding test target columns. Do not pool absolute errors across cell systems.",
        scope="Exploratory replication prompted by the forward study. RPE1 was used in earlier development; reciprocal transfer reuses each direction as an observed source in the other one. This cannot be treated as independent biological replication or as a setting with no source measurement.",
    )


def cycle(count, seed):
    idx = np.random.default_rng(seed).permutation(count)
    rev = np.empty_like(idx)
    rev[idx] = np.roll(idx, 1)
    assert np.all(idx != rev[idx])
    return rev


def raw():
    src = js(T / "external_source.json")
    root = ROOT / "data/raw/replogle_rpe1_essential/perturb_processed.h5ad"
    other = TMP / "k562_filtered.h5ad"
    assert digest(root) == src["sha256"]["source_h5ad"] and digest(other) == src["sha256"]["h5ad"]
    paired = W / "evidence/k562_index.npz"
    assert digest(paired) == src["sha256"]["index"]
    original = dict(np.load(paired))
    X, gene, cond = load_raw(root)
    target = original["targets"].tolist()
    raw_targets = set(z.split("+")[0] for z in cond if z.endswith("+ctrl"))
    metadata = ROOT / "data/processed/replogle_rpe1_essential/seed1/metadata.json"
    assert digest(metadata) == src["sha256"]["ref_meta"]
    meta = js(metadata)
    covered = {z.split("+")[0] for z in meta["conditions"] if z.endswith("+ctrl")}
    names = target + sorted(covered - set(target))
    assert len(covered) == len(names) == 1534 and set(cond) == {
        q + "+ctrl" for q in raw_targets
    } | {"ctrl"}
    omitted = sorted(raw_targets - covered)
    dropped = meta["go_filtering"]
    assert (
        len(raw_targets) == 1543
        and len(omitted) == 9
        and {a + "+ctrl" for a in omitted} == set(dropped["excluded_conditions"])
    )
    omitted_counts = np.array([np.sum(cond == q + "+ctrl") for q in omitted])
    assert omitted_counts.sum() == dropped["n_excluded_cells"] == 1310
    intersect = sorted(set(omitted) & set(original["other_k562_targets"]))
    assert len(intersect) == 5
    where = column_lookup(gene)
    ids, C, mu, var = controls(X, cond)
    allowed = np.array(sorted(where.values()), int)
    score = var / (mu + 0.05)
    cols = allowed[np.lexsort((allowed, -score[allowed]))[:1000]]
    output = gene[cols].astype(str)
    allcov = np.array([where.get(s, -1) for s in names])
    cx = C[:, allcov.clip(min=0)].toarray()
    cx[:, allcov < 0] = 0
    y, ns, obs, lab = means(X, cond, names)
    assert len(obs) + len(ids) == dropped["n_retained_cells"] == len(cond) - sum(omitted_counts)
    response = y[:843, allcov.clip(min=0)]
    response[:, allcov < 0] = 0.0
    del X, C
    Y, g, n = load_raw(other)
    lookup = column_lookup(g)
    ki, _, km, _v = controls(Y, n)
    prof, nk, _r, _s = means(Y, n, target)
    assert np.array_equal(nk, original["count"]) and np.array_equal(
        ns[:843], original["source_count"]
    )
    kprior = prof - km
    gi = np.array([lookup.get(s, -1) for s in output])
    shared = np.zeros((843, 1000))
    shared[:, gi >= 0] = kprior[:, gi[gi >= 0]]
    public = dict(
        genes=output,
        targets=np.asarray(names),
        control_mean=mu[cols],
        truth=y[:, cols],
        count=ns,
        omitted_symbols=omitted,
        omitted_counts=omitted_counts,
        raw_rpe1_targets=sorted(raw_targets),
        k562_extra_overlap=intersect,
        mask=np.asarray(names)[:, None] == output[None, :],
        fold=original["fold"],
        train_rank=original["train_rank"],
        source_count=nk,
        source_present=gi >= 0,
        random_source=cycle(843, 501121),
        random_annotation=cycle(1534, SEED),
    )
    train = dict(
        xctrl=cx,
        target_loc=np.arange(len(names)),
        resp=response,
        source_delta=kprior,
        source_panel=shared,
    )
    return (
        public,
        train,
        dict(
            ctrl=int(len(ids)),
            matched=int(ns[:843].sum()),
            rest=int(ns[843:].sum()),
            total_cells=int(len(cond)),
            excluded=int(omitted_counts.sum()),
            measured=int((allcov >= 0).sum()),
            aligned=int((gi >= 0).sum()),
        ),
    )


def unmatched(z):
    metadata = T / "reverse_unmatched.json"
    path = OUT / "unmatched.npz"
    if metadata.exists():
        assert js(metadata)["lock"] == digest(LOCK) and js(metadata)["forecast"] == digest(path)
        return digest(metadata)
    named = z["targets"].tolist()
    kernels, hits = k.annotation_kernels(named)
    # Use direct symbols and the original unmatched study's exact training representation.
    d = object.__new__(e.Data)
    d.n = 843
    d.seed = k.SEED
    d.targets = d.all = named
    d.mask = z["mask"]
    d.Z = np.eye(len(named))
    d.Zg = e.ten(d.Z)
    d.y = e.ten(z["truth"][:843])
    d.ctl = z["control_mean"]
    d.count = e.ten(z["count"][:843])
    d.resp = e.ten(z["resp"])
    C = e.ten(z["xctrl"])
    d.stat = torch.stack([C.mean(0).log1p(), (C > 0).double().mean(0), C.std(0).log1p()], 1)
    base = {key: e.ten(G) for key, G in kernels.items()}
    base["ctrl"] = e.flat_profile(C)
    forecasts = {}
    hist = {}
    for arm in ("complete", "no_arena", "wrong_annotation"):
        d.Ks = base.copy()
        if arm == "wrong_annotation":
            ix = torch.as_tensor(z["random_annotation"], device=DEVICE)
            for key in set(base) - {"pt", "ctrl"}:
                d.Ks[key] = base[key].index_select(0, ix).index_select(1, ix)
        pred, stack, rank, single_view, record = s.fit_predict(
            d, "no_arena" if arm == "no_arena" else "complete"
        )
        forecasts[arm] = pred
        if arm == "complete":
            forecasts["genept"] = single_view
            forecasts["mean"] = np.broadcast_to(z["truth"][:843].mean(0), pred.shape)
        assert np.array_equal(forecasts["genept"], single_view)
        hist[arm] = record
    assert all(np.isfinite(p).all() and p.shape == (691, 1000) for p in forecasts.values())
    np.savez(path, **forecasts)
    dump(
        metadata,
        dict(
            utc=utc(),
            lock=digest(LOCK),
            forecast=digest(path),
            weights=hist,
            coverage={k: [int(x[:843].sum()), int(x[843:].sum())] for k, x in hits.items()},
        ),
    )
    print(utc(), "reverse unmatched fitted", flush=True)
    return digest(metadata)


def paired(z):
    (lookup, prior), cov = c.assets()
    z["bank_ix"] = np.array([lookup[q] for q in z["targets"]])
    # e.make accesses xctrl and resp only at active target positions.
    z["xctrl"] = z["xctrl"].astype("float32")
    e.FAMILY = k.family

    def crossed(d, fit, q):
        avg, p = e.extended(d, fit, q)
        if d.source is not None:
            p.pop("external_cross")
        return avg, p

    k.family = crossed
    mappings = [None, np.arange(843), z["random_source"]]
    files = {}
    for f in range(5):
        fold = z["fold"][f]
        test = np.flatnonzero(fold == 2)
        fit = np.flatnonzero(fold == 0)
        fit = fit[np.argsort(z["train_rank"][f, fit])]
        for b, pct in e.BUDGETS.items():
            tr = np.sort(fit[: int(len(fit) * pct)])
            key = f"{f}_{b}"
            meta = T / f"reverse_{key}.json"
            target = OUT / (key + ".npz")
            if meta.exists():
                assert js(meta)["lock"] == digest(LOCK) and js(meta)["forecast"] == digest(target)
            else:
                begin = time.perf_counter()
                pred = {}
                hist = {}
                for arm, (head, index) in ARMS.items():
                    d = e.make(z, prior, f, tr, test, mappings[index])
                    y, _, _, _, rec = s.fit_predict(d, head)
                    assert np.isfinite(y).all() and y.shape == (len(test), 1000)
                    hist[arm] = rec
                    pred[arm] = y
                assert all(rec["folds"] == hist["none"]["folds"] for rec in hist.values())
                np.savez(target, train=tr, test=test, **pred)
                dump(
                    meta,
                    dict(
                        utc=utc(),
                        lock=digest(LOCK),
                        forecast=digest(target),
                        weights=hist,
                        budget=b,
                        f=f,
                        nfit=len(tr),
                    ),
                )
                print(
                    utc(),
                    key,
                    len(tr),
                    len(test),
                    round(time.perf_counter() - begin, 2),
                    flush=True,
                )
            files[key] = digest(meta)
    return files


def run():
    assert js(LOCK)["protocol"] == design() and js(a.LOCK)["protocol"] == a.design()
    assert js(c.LOCK)["plan"] == c.protocol() and js(k.LOCK)["plan"] == k.protocol()
    torch.set_num_threads(3)
    torch.manual_seed(k.SEED)
    OUT.mkdir(exist_ok=True)
    info, signals, counts = raw()
    print(utc(), counts, flush=True)
    idx = OUT / "index.npz"
    if idx.exists():
        with np.load(idx) as prior:
            assert all(np.array_equal(prior[m], x) for m, x in info.items())
    else:
        np.savez(idx, **info)
    z = {**info, **signals}
    h = unmatched(z)
    p = paired(z)
    dump(
        T / "reverse_complete.json",
        dict(
            utc=utc(), lock=digest(LOCK), index=digest(idx), counts=counts, unmatched=h, records=p
        ),
    )
    print(utc(), "REVERSE_DONE", flush=True)


if __name__ == "__main__":
    from layout import prepare_outputs

    prepare_outputs()
    if sys.argv[1] == "freeze":
        assert not LOCK.exists()
        dump(LOCK, dict(utc=utc(), protocol=design()))
        print("REVERSE_LOCK", digest(LOCK))
    elif sys.argv[1] == "fit":
        assert not (T / "reverse_complete.json").exists()
        run()
    else:
        raise ValueError("freeze or fit")
