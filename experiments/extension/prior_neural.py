"""Matched K562 neural experiment. The intervention changes the prior Gram only.
Uses the exact external_neural module for splits, training, validation and inference.
"""

import sys
from pathlib import Path
import numpy as np
import torch
import knowledge_test as kt
import external_neural as n
from external_prepare import T, W, TMP, digest, utc
from v2_assets import js, dump

LOCK = T / "prior_freeze.json"
ASSET = W / "evidence/prior_input.npz"
DETAIL = T / "prior_input.json"
ORIGINAL = n.load
IDENTITY = n.identity
WEIGHTS = {"pt": 0.5, "facts": 0.15, "lex": 0.15, "go": 0.20}


def protocol():
    return dict(
        script=digest(Path(__file__)),
        neural=digest(Path(n.__file__)),
        basis=digest(Path(kt.__file__)),
        kblock=digest(kt.LOCK),
        source=digest(T / "external_source.json"),
        splits=digest(T / "external_plan.json"),
        training=n.PROTOCOL,
        weights=WEIGHTS,
        feature_system="Rebuild fixed label-free annotation kernels on the known 843-symbol registry. Preserve exact baseline alias-resolved GenePT. Symmetric square root of weighted Gram, right orthogonal Procrustes to GenePT. Norm and dimension preserved. Missing summaries contribute no cross-similarity. No outcome labels or QA pairs used in the mapping.",
        primary="Five target folds paired direct neural replacement vs unmodified neural. Ratio of pooled target MSEs, paired target bootstrap. No change to earlier estimands.",
        secondary="Delta Pearson, discrimination, MSE excluding test target columns per fold, sensitivity of the fixed 0.10 neural/0.90 statistical predictor. Same validation-based selection as original training.",
        scope="Exploratory follow-up informed by independent-target KB experiment on the same cell system. Registered during training of plain neural before comparing matched test folds. No model selection on matched test performance.",
    )


def build():
    assert js(LOCK)["protocol"] == protocol() and js(kt.LOCK)["plan"] == kt.protocol()
    torch.set_num_threads(4)
    torch.manual_seed(kt.SEED)
    with np.load(n.DATASET) as ar:
        targets = ar["targets"].tolist()
        ix = np.array([ar["input_genes"].tolist().index(g) for g in targets])
        genept = ar["genept"]
    assert len(set(targets)) == 843
    features, cov = kt.annotation_kernels(targets)
    raw = genept[ix].astype("float64")
    # Preserve the actual neural input including the baseline alias registry.
    # Exact symbol lookups miss 4 targets and map one shared symbol differently.
    with np.load(n.DATASET) as ar:
        bank = kt.ROOT / "data/functional_prior_v1/target_bank.npz"
        assert digest(bank) == js(T / "external_source.json")["sha256"]["bank"]
        assert np.array_equal(raw, np.load(bank)["normalized_vectors"][ar["bank_ix"]])
    features["pt"] = kt.K(raw)
    G = sum(w * features[k] for k, w in WEIGHTS.items())
    assert np.allclose(G.diagonal(), 1.0)
    vals, vecs = np.linalg.eigh((G + G.T) * 0.5)
    assert vals.min() > -1.0e-8
    L = (vecs * np.sqrt(vals.clip(min=0))) @ vecs.T
    U, S, Vt = np.linalg.svd(L.T @ raw, full_matrices=False)
    candidate = np.zeros_like(genept)
    candidate[ix] = (L @ U) @ Vt
    new = candidate[ix].astype("float64")
    err = float(np.max(np.abs(new @ new.T - G)))
    alignment = (new * raw).sum(1)
    assert err < 5e-6 and candidate.shape == genept.shape
    np.savez(
        ASSET, prior=candidate, targets=targets, indices=ix, original=genept, expected=G, **cov
    )
    info = dict(
        utc=utc(),
        lock=digest(LOCK),
        asset=digest(ASSET),
        max_error=err,
        norm_range=[
            float(x) for x in [np.linalg.norm(new, axis=1).min(), np.linalg.norm(new, axis=1).max()]
        ],
        median_cosine=float(np.median(alignment)),
        coverage={k: int(v.sum()) for k, v in cov.items()},
    )
    dump(DETAIL, info)
    print(info, flush=True)


def load():
    data = ORIGINAL()
    with np.load(ASSET) as ar:
        assert data.targets == ar["targets"].tolist() and np.array_equal(
            data.genept.numpy(), ar["original"]
        )
        prior = ar["prior"]
        assert np.array_equal(ar["indices"], data.perturbations[:-1, 0].cpu().numpy())
    data.genept = torch.from_numpy(prior)
    data.prior.update(
        intervention=WEIGHTS,
        asset_sha256=digest(ASSET),
        nonzero_norm_range=js(DETAIL)["norm_range"],
    )
    return data


def paths(f):
    return TMP / f"prior_{f}.pt", n.PRED / f"prior_{f}.npz", T / f"prior_{f}.json"


def identity():
    return dict(
        **IDENTITY(),
        prior_script=digest(Path(__file__)),
        prior_lock=digest(LOCK),
        prior_data=digest(DETAIL),
    )


def fit():
    assert js(LOCK)["protocol"] == protocol()
    assert js(DETAIL)["lock"] == digest(LOCK) and js(DETAIL)["asset"] == digest(ASSET)
    print(utc(), "fitting prior variant", flush=True)
    n.paths = paths
    n.identity = identity
    n.load = load
    n.main()
    print(utc(), "PRIOR_DONE", flush=True)


if __name__ == "__main__":
    from layout import prepare_outputs

    prepare_outputs()
    if sys.argv[1] == "freeze":
        assert not LOCK.exists()
        dump(LOCK, dict(utc=utc(), protocol=protocol()))
        print("PRIOR_LOCK", digest(LOCK), flush=True)
    elif sys.argv[1] == "build":
        assert not DETAIL.exists()
        build()
    elif sys.argv[1] == "fit":
        fit()
    else:
        raise ValueError("freeze, build or fit")
