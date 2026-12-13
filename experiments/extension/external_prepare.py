"""Rebuild the K562 matched-target test, using only controls for output-panel selection.
Fit inputs data include matching same-target measurements from the separate RPE1 study.
"""

import json, hashlib
from pathlib import Path
import numpy as np
from layout import ROOT, W, V, TMP, T


import datetime, zipfile, h5py, shutil
from scipy import sparse
from collections import Counter

PATH = ROOT / "data/raw/replogle_k562_essential/perturbations.zip"
PUBHASH = "e769c89aa876061fdb3ac02a8de274f19a741a4f95decf14a52fd621d1eea319"
SEED = 121226


def utc():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def digest(path):
    with path.open("rb") as fp:
        return hashlib.file_digest(fp, "sha256").hexdigest()


def getlabel(h, c):
    x = h[c]
    if isinstance(x, h5py.Group):
        return x["categories"].asstr()[:][x["codes"][:]]
    if x.dtype.kind in "iu":
        return h[c.split("/")[0] + "/__categories/" + c.split("/")[1]].asstr()[:][x[:]]
    return x.asstr()[:]


def load_raw(p):
    with h5py.File(p, "r") as h:
        x = h["X"]
        assert x.attrs["encoding-type"] == "csr_matrix"
        A = sparse.csr_matrix(
            (x["data"][:], x["indices"][:], x["indptr"][:]), shape=x.attrs["shape"]
        )
        genes = getlabel(h, "var/gene_name")
        cond = getlabel(h, "obs/condition")
        assert A.shape == (len(cond), len(genes))
    return A, genes, cond


def means(X, c, t):
    key = {g + "+ctrl": i for i, g in enumerate(t)}
    ids = np.array([key.get(g, -1) for g in c])
    keep = np.flatnonzero(ids >= 0)
    label = ids[keep]
    n = np.bincount(label, minlength=len(t))
    assert n.min() > 0
    op = sparse.csr_matrix((1.0 / n[label], (label, keep)), shape=(len(t), X.shape[0]))
    return (op @ X).toarray(), n, keep, label


def controls(X, cond):
    ids = np.flatnonzero(cond == "ctrl")
    ref = X[ids].astype("float64")
    m = ref.sum(0).A1 / len(ids)
    v = np.maximum(ref.power(2).sum(0).A1 / len(ids) - m * m, 0.0)
    return ids, ref, m, v


def column_lookup(ss):
    q = Counter(ss)
    return {k: i for i, k in enumerate(ss) if q[k] == 1 and k}


def prepare():
    if (T / "external_source.json").exists():
        raise FileExistsError("Use a fresh LITEPERT_EXTENSION_OUT for a new preparation.")
    assert PATH.is_file() and digest(PATH) == PUBHASH
    zfile = TMP / "k562_filtered.h5ad"
    with zipfile.ZipFile(PATH) as z:
        members = [f for f in z.infolist() if f.filename.endswith("perturb_processed.h5ad")]
        assert len(members) == 1
        with z.open(members[0]) as fp, zfile.open("wb") as f:
            shutil.copyfileobj(fp, f, 1024 * 1024 * 8)
    R = ROOT / "data/processed/replogle_rpe1_essential/seed1"
    rsource = ROOT / "data/raw/replogle_rpe1_essential/perturb_processed.h5ad"
    source = json.loads((R / "metadata.json").read_text())
    rtargets = {g.split("+")[0] for g in source["conditions"] if g.endswith("+ctrl")}
    assert len(rtargets) == 1534
    asset = json.loads((V / "tables/feature_assets.json").read_text())
    bank = ROOT / "data/functional_prior_v1/target_bank.npz"
    assert digest(bank) == asset["files"]["data/functional_prior_v1/target_bank.npz"]
    mapidx = asset["mapping"]
    G = np.load(bank)["normalized_vectors"].astype(np.float32)
    X, genes, cond = load_raw(zfile)
    kt = set(g.split("+")[0] for g in set(cond) if g.endswith("+ctrl"))
    target = sorted(kt & rtargets)
    assert len(kt) == 1092 and len(target) == 843 and set(target) <= set(mapidx)
    assert set(cond) == {a + "+ctrl" for a in kt} | {"ctrl"}
    kidx = column_lookup(genes)
    ids, CK, mu, var = controls(X, cond)
    assert len(ids) == 10691
    allowed = np.array(sorted(kidx.values()), int)
    dispersion = var / (mu + 0.05)
    pi = allowed[np.lexsort((allowed, -dispersion[allowed]))[:1000]]
    output = genes[pi].tolist()
    inputs = output + [g for g in target if g not in output]
    assert len(set(inputs)) == len(inputs)
    icol = np.array([kidx.get(g, -1) for g in inputs])
    cx = CK[:, icol.clip(min=0)].toarray().astype(np.float32)
    cx[:, icol < 0] = 0.0
    Kmeans, count, keep, yid = means(X, cond, target)
    Y = X[keep][:, pi].toarray().astype("float32")
    V0 = np.zeros((len(inputs), 1536), dtype=np.float32)
    for g in target:
        V0[inputs.index(g)] = G[mapidx[g]]
    print(
        utc(), "K562 cells", X.shape, "ctrl", len(ids), "match-target cells", len(keep), flush=True
    )
    kshape = X.shape
    del X, CK
    tq = np.array([kidx.get(g, -1) for g in target])
    resp = Kmeans[:, tq.clip(min=0)]
    resp[:, tq < 0] = 0.0
    S, refgenes, rcond = load_raw(rsource)
    rids, CS, rmu, rvar = controls(S, rcond)
    Smeans, rcount, _, _ = means(S, rcond, target)
    rlookup = column_lookup(refgenes)
    rpanel = np.array([rlookup.get(g, -1) for g in output])
    match = rpanel >= 0
    # RPE1 prior is computed solely from matching RPE1 perturbations and RPE1 controls.
    rdelta = Smeans - rmu
    shared = np.zeros((len(target), len(output)))
    shared[:, match] = rdelta[:, rpanel[match]]
    tgmask = np.array([[g == a for g in output] for a in target], bool)
    s_mask = np.array([[g == a for g in refgenes] for a in target], bool)
    print(utc(), "RPE1 cells", S.shape, "common panel genes", int(match.sum()), flush=True)
    n = len(target)
    rng = np.random.default_rng(SEED)
    ii = rng.permutation(n)
    partition = np.empty(n, int)
    partition[ii] = np.arange(n) % 5
    split = np.zeros((5, n), int)
    order = np.full((5, n), -1, int)
    for j in range(5):
        split[j, partition == j] = 2
        left = np.flatnonzero(partition != j)
        shuffle = rng.permutation(left)
        size = round(0.10 * n)
        split[j, shuffle[:size]] = 1
        order[j, shuffle[size:]] = np.arange(len(left) - size)
    assert np.all((split == 2).sum(0) == 1)
    key = TMP / "dataset.npz"
    np.savez(
        key,
        targets=target,
        genes=output,
        input_genes=inputs,
        fold=split,
        train_rank=order,
        control_mean=mu[pi],
        truth=Kmeans[:, pi],
        xctrl=cx,
        cell_y=Y,
        cell_label=yid,
        genept=V0,
        count=count,
        source_count=rcount,
        source_delta=rdelta,
        source_panel=shared,
        source_direct=s_mask,
        source_gene_present=match,
        mask=tgmask,
        target_loc=[inputs.index(g) for g in target],
        resp=resp,
        bank_ix=[mapidx[g] for g in target],
    )
    evidence = W / "evidence"
    evidence.mkdir(exist_ok=True)
    small = evidence / "k562_index.npz"
    np.savez(
        small,
        targets=target,
        genes=output,
        fold=split,
        train_rank=order,
        control_mean=mu[pi],
        truth=Kmeans[:, pi],
        count=count,
        source_count=rcount,
        source_gene_present=match,
        mask=tgmask,
        other_k562_targets=sorted(kt - set(target)),
    )
    r = dict(
        timestamp=utc(),
        origin="Harvard Dataverse file 7458695",
        source="GEARS processed release",
        k562_shape=kshape,
        rpe1_shape=S.shape,
        unique_k562_genes=len(kidx),
        control_cells=len(ids),
        matched_cells=len(keep),
        matched_targets=len(target),
        all_k562_targets=len(kt),
        k562_target_columns=int((tq >= 0).sum()),
        heldout_target_overlap="same-target RPE1 permitted ONLY for named transfer models",
        input_genes=len(inputs),
        direct_output_count=int(tgmask.sum()),
        common_panel_genes=int(match.sum()),
        selected_panel="K562 controls only. Top 1000 var/(mean+0.05), unique symbols, raw index breaks ties.",
        splits="seed 121226. Five outer partitions; every K562 target assessed once; validation approx 10 percent of full target set per fold.",
        sha256={
            name: digest(p)
            for name, p in [
                ("archive", PATH),
                ("h5ad", zfile),
                ("source_h5ad", rsource),
                ("ref_meta", R / "metadata.json"),
                ("bank", bank),
                ("feature_map", V / "tables/feature_assets.json"),
                ("data", key),
                ("index", small),
                ("prep", Path(__file__)),
            ]
        },
    )
    (T / "external_source.json").write_text(json.dumps(r, indent=2))
    print(utc(), "K_READY", r["sha256"]["data"], flush=True)


if __name__ == "__main__":
    from layout import prepare_outputs

    prepare_outputs()
    prepare()
