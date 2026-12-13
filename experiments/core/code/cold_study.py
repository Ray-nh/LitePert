"""Control-defined output panel and new fivefold target-blocked stress test of regression heads.
Run after v2_assets.py with the raw CSR and prepared seed 1 inputs.
First call freeze, then fit. Recompute scores separately with cold_score.py.
"""

from core_paths import require_run, RUN
from v2_assets import save_arrays, write_record
from core_runtime import DEVICE, device_label
import datetime, json, sys, time
from pathlib import Path
import h5py
import numpy as np
import torch
from scipy import sparse
from v2_assets import B, O, T, P, sha, js
from v3_model import Data, ten, bank, flat_profile, fit_stack, forward
from v4_train import compose, train

NAMES = ("adamson", "norman", "replogle_rpe1_essential")
OUT = RUN / "evidence/cold"
LOCK = T / "cold_freeze.json"
SEED = 20261212


def utc():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def design():
    return dict(
        outer="5 balanced folds of targets, one random owning target per canonical condition. Exclude any fit condition using any held target.",
        train="All eligible canonical conditions, or a nested random floor(50%) sample. All controls retained. No checkpoints, anchor or neural fusion.",
        initial_seed=SEED,
        inner="v3_model four training-only blocked OOF folds. v4_train 120-step ranking calibration. No refit on outer outcomes.",
        primary="Condition-weighted MSE for rank vs genept per dataset at both budgets. No combining budgets or protocols.",
        secondary="Condition-weighted delta Pearson, PDS, training mean and NNLS stack. Rank is a head and not the complete LitePert-MV.",
        panel="Top 1000 variance / (mean + .05) from retained control cells only, tie broken by raw column index.",
        cohort="Existing QC-retained cells on three previously studied datasets. Equal condition names after target sorting and ctrl removal are pooled before splitting.",
        code={
            p.name: sha(p)
            for p in [
                Path(__file__),
                *[O / "code" / f for f in ("v2_assets.py", "v3_model.py", "v4_train.py")],
            ]
        },
        feature_file=sha(P / "similarity.npz"),
        feature_map=sha(T / "feature_assets.json"),
    )


def prepare(d, j, assets):
    root = B / "data/processed" / d / "seed1"
    path = B / "data/raw" / d / "perturb_processed.h5ad"
    meta = js(root / "metadata.json")
    orig = np.load(root / "original_row_indices.npy")
    labels = np.load(root / "condition_ids.npy")
    ctrl = np.load(root / "control_idx.npy")
    with h5py.File(path, "r") as h:
        x = h["X"]
        assert x.attrs["encoding-type"] == "csr_matrix"
        raw = sparse.csr_matrix((x["data"][:], x["indices"][:], x["indptr"][:]), shape=x.attrs["shape"])
        x = h["var/gene_name"]
        syms = (
            x.asstr()[:]
            if x.dtype.kind not in "iu"
            else h["var/__categories/gene_name"].asstr()[:][x[:]]
        )
    assert np.array_equal(syms[meta["output_gene_indices"]], meta["output_genes"])
    assert len(set(syms)) == len(syms)
    assert len(set(orig)) == len(orig) == len(labels) and orig.min() >= 0 and orig.max() < raw.shape[0]
    names = meta["conditions"]
    genes = meta["input_genes"]
    tc = [tuple(sorted(genes[t] for t in meta["pert_gene_indices"][c])) for c in names]
    assert all(v == tuple(sorted(t for t in c.split("+") if t != "ctrl")) for c, v in zip(names, tc))
    assert np.array_equal(np.sort(ctrl), np.flatnonzero(labels == names.index("ctrl")))
    keys = sorted(set(tc) - {()})
    assert len(keys) == [81, 230, 1534][j]
    cn = np.asarray(["+".join(g) for g in keys])
    targets = sorted({g for k in keys for g in k})
    tg = {g: i for i, g in enumerate(targets)}
    Z = np.zeros((len(keys), len(targets)))
    for i, k in enumerate(keys):
        for g in k:
            Z[i, tg[g]] = 1.0
    # Only retained controls contribute to output-panel selection.
    ref = raw[orig[ctrl]].astype("float64")
    mu = np.asarray(ref.mean(0)).ravel()
    var = np.maximum(np.asarray(ref.power(2).mean(0)).ravel() - mu**2, 0)
    panel = np.lexsort((np.arange(len(mu)), -var / (mu + 0.05)))[:1000]
    idx = {g: i for i, g in enumerate(syms)}
    loc = np.array([idx.get(g, -1) for g in targets])
    assert np.array_equal(loc, np.array([meta["input_gene_indices"][genes.index(g)] for g in targets]))
    C = ref[:, loc.clip(min=0)].toarray()
    C[:, loc < 0] = 0.0
    C = ten(C)
    lookup, reg = assets
    a = [lookup[g] for g in targets]
    assert len(a) == len(set(a))
    ix = torch.tensor(a, device=DEVICE)
    Ks = {n: k.index_select(0, ix).index_select(1, ix) for n, k in reg.items()}
    Ks["ctrl"] = flat_profile(C)
    stat = torch.stack([C.mean(0).log1p(), (C > 0).double().mean(0), C.std(0).log1p()], 1)
    keep = np.flatnonzero(labels != names.index("ctrl"))
    ki = {k: i for i, k in enumerate(keys)}
    code = np.array([ki.get(c, -1) for c in tc])[labels[keep]]
    count = np.bincount(code)
    assert count.min() > 0 and len(count) == len(keys) and count.sum() + len(ctrl) == len(labels)
    # Each row is an isolated condition mean. Fitting functions receive only training rows.
    M = sparse.csr_matrix((1.0 / count[code], (code, orig[keep])), shape=(len(keys), raw.shape[0]))
    allmeans = (M @ raw).toarray()
    assert np.isfinite(allmeans).all()
    mask = np.zeros((len(keys), len(panel)), bool)
    pi = {g: i for i, g in enumerate(syms[panel])}
    for i, k in enumerate(keys):
        for g in k:
            if g in pi:
                mask[i, pi[g]] = True
    src = [
        root / n
        for n in ("metadata.json", "original_row_indices.npy", "condition_ids.npy", "control_idx.npy")
    ] + [path]
    log = dict(
        sha256={str(p.relative_to(B)): sha(p) for p in src},
        n_controls=len(ctrl),
        n_cells=len(orig),
        targets=len(targets),
        measured=int((loc >= 0).sum()),
        n_canonical=len(keys),
        n_original=len(names) - 1,
        n_direct_coordinates=int(mask.sum()),
        folds=[],
    )
    rng = np.random.default_rng(SEED + j)
    split = np.empty(len(targets), int)
    split[rng.permutation(len(targets))] = np.arange(len(targets)) % 5
    owner = np.array([split[rng.choice(np.flatnonzero(z))] for z in Z])
    for fold in range(5):
        t = time.perf_counter()
        q = np.flatnonzero(owner == fold)
        held = split == fold
        fit = np.flatnonzero(Z[:, held].sum(1) == 0)
        half = np.sort(rng.choice(fit, len(fit) // 2, replace=False))
        assert (Z[q][:, held].sum(1) > 0).all() and not np.intersect1d(fit, q).size
        detail = dict(
            fold=fold, query=len(q), held=int(held.sum()), eligible=len(fit), n_half=len(half), fits={}
        )
        pred = {}
        for b, f in [("full", fit), ("half", half)]:
            data = object.__new__(Data)
            order = np.r_[f, q]
            data.seed = SEED + fold + 10 * j
            data.n = len(f)
            data.all = cn[order].tolist()
            data.targets = targets
            data.Z = Z[order]
            data.Zg = ten(data.Z)
            data.mask = mask[order]
            data.Ks = Ks
            data.ctl = mu[panel]
            data.stat = stat
            data.y = ten(allmeans[f][:, panel])
            data.count = ten(count[f])
            pr = allmeans[f][:, loc.clip(min=0)]
            pr[:, loc < 0] = 0.0
            data.resp = ten(pr)
            model = fit_stack(data)
            rows, coords = compose(data, model)
            ranked = train(data, rows, coords, model)
            ids = np.arange(len(f), len(order))
            pred[b + "_mean"] = np.repeat(data.y.mean(0).cpu().numpy()[None, :], len(q), axis=0)
            initial = forward(data, model, ids)
            pred[b + "_genept"] = initial["genept"]
            pred[b + "_stack"] = initial["stack"]
            pred[b + "_rank"] = forward(data, ranked, ids)["stack"]
            detail["fits"][b] = dict(
                model=model, rank=ranked, seed=data.seed, n_train_cells=int(count[f].sum())
            )
            del rows, initial, data
        file = OUT / f"{d}_{fold}.npz"
        save_arrays(
            file,
            conditions=cn[q],
            train_full=cn[fit],
            train_half=cn[half],
            heldout=np.asarray(targets)[held],
            output_genes=syms[panel].astype(str),
            truth=allmeans[q][:, panel],
            control_mean=mu[panel],
            **pred,
        )
        detail.update(file=file.name, sha256=sha(file), time_s=time.perf_counter() - t)
        log["folds"].append(detail)
        print(utc(), d, fold, len(q), len(fit), len(half), round(detail["time_s"], 1), flush=True)
    return log


if __name__ == "__main__":
    require_run()
    torch.set_num_threads(4)
    torch.manual_seed(SEED)
    if sys.argv[1] == "freeze":
        assert not LOCK.exists()
        write_record(LOCK, dict(utc=utc(), design=design()))
        print("locked", sha(LOCK))
    elif sys.argv[1] == "fit":
        assert design() == js(LOCK)["design"]
        assert not (T / "cold_complete.json").exists()
        OUT.mkdir(exist_ok=True, parents=True)
        print(utc(), "start", device_label())
        costs = bank()
        for j, d in enumerate(NAMES):
            log = prepare(d, j, costs)
            write_record(T / f"cold_{d}.json", log)
        write_record(
            T / "cold_complete.json",
            dict(utc=utc(), freeze=sha(LOCK), logs={d: sha(T / f"cold_{d}.json") for d in NAMES}),
        )
        print(utc(), "COLD_DONE")
    else:
        raise ValueError("freeze or fit")
