"""Unmatched K562 challenge. No perturbation measurements from another cell system.
Read only regression covariates from the five upstream annotation files. SC-Arena
test questions, answer labels and evaluator outputs are never loaded here.
"""

import sys, time
from pathlib import Path
import numpy as np
from layout import ROOT, W, TMP, CORE_CODE


from external_prepare import utc, digest, T, V, load_raw, means, controls, column_lookup
from core_runtime import DEVICE
from scipy import sparse
from scipy.optimize import nnls
import csv, torch
import v3_model as vm
from v3_model import ten, flat_profile, Data
from v2_assets import dump, js
import v4_train as rk

A = ROOT / "data/mechanism_v1/assets"
FP = ROOT / "checkpoints/scouter_genept_original_ada.parquet"
CAP = TMP / "kb_data.npz"
SEED = 20261213
NNULL = 99
METHODS = ("complete", "no_arena", "no_genept", "no_go", "no_prose", "no_response")
REF = {
    "gene_ontology_C.csv": "5805c94195e698322941878023f86928b792eebe765f0a69e3aafe254f669171",
    "gene_ontology_F.csv": "db4c2276020318486bd43dc1442efcbadd9f4e27c974b4411d48144624ff5edf",
    "gene_ontology_P.csv": "7467f83772153d7f713e0c79c0340f7d1a74e8720f05a96e0b45431c46584257",
    "NCBI_summary_of_genes.json": "3db721b7cfbc35795428c6a7ab4e8a9c59fb5f5ccb8c64af50dd3c97c2d4de2e",
    "NCBI_UniProt_summary_of_genes.json": "319897d7e2f8a0306bccdf2d022982b3c8321dbec8273739094021d57e414c31",
}
LOCK = T / "kb_freeze.json"
from sklearn.feature_extraction.text import TfidfVectorizer


def protocol():
    return dict(
        script=digest(Path(__file__)),
        annotation_hash=REF,
        seed=SEED,
        n_perm=NNULL,
        arms=list(METHODS),
        cohort=digest(T / "external_source.json"),
        genept=digest(FP),
        encoder={p.name: digest(p) for p in sorted((A / "encoder").iterdir()) if p.is_file()},
        base={p: digest(CORE_CODE / p) for p in ("v3_model.py", "v4_train.py", "v2_assets.py")},
        panel="Same 1000 K562 control-only genes. Published log expression. All 843 K562 labels with RPE1 counterparts for fitting. All remaining 249 for assessment. Never use RPE1 response values here.",
        covariates="Official SC-Arena annotation files. No evaluator or benchmark question data, generated answers or solutions. NCBI and UniProt prose encoded with a frozen MiniLM and lexical TFIDF, GO labels are exact sets. Direct GenePT lookup by symbol, missing rows assigned identity kernel. No targets excluded for missingness.",
        primary="MSE of complete vs no_arena. Both use GenePT, the complete one additionally has explicit upstream annotation kernels. Re-estimate OOF mixture weights in each arm. Report all ablations vs complete. Fixed mean of NNLS and rank calibration.",
        placebo="99 permutations of target mapping of all five explicit annotation sources together, including retraining. GenePT and within-study covariates unchanged. One-sided Monte Carlo percentile (1 + count of placebo MSE <= actual MSE) / 100.",
        supplementary="Retrieve PDS, delta Pearson, no direct output coordinates and subset absent from the original 1667-symbol registry, without tuning. These exploratory analyses use the same cell study as the transfer evaluation.",
    )


def K(X):
    if sparse.issparse(X):
        X = X.tocsr()
    else:
        X = np.asarray(X, dtype="float64")
    G = X @ X.T
    if sparse.issparse(G):
        G = G.toarray()
    s = G.diagonal().copy()
    denom = np.sqrt(np.maximum(s, 1e-12))
    G = G / (denom[:, None] * denom[None, :])
    np.fill_diagonal(G, 1.0)
    return G


def annotation_kernels(targets):
    import pyarrow.parquet as pq
    from transformers import AutoTokenizer, AutoModel

    ix = {g: i for i, g in enumerate(targets)}
    for f, h in REF.items():
        assert digest(A / f) == h
    tbl = pq.read_table(FP, filters=[("gene_id", "in", targets)])
    assert tbl.num_columns == 1537
    ke = tbl["gene_id"].to_pylist()
    x = np.zeros((len(targets), 1536))
    rows = np.column_stack([tbl[str(i)].to_numpy() for i in range(1536)])
    x[[ix[g] for g in ke]] = rows
    present = np.linalg.norm(x, axis=1) > 1.0e-9
    X = {"pt": K(x)}
    docs = []
    for name in ["NCBI_summary_of_genes.json", "NCBI_UniProt_summary_of_genes.json"]:
        text = js(A / name)
        docs.append([text.get(g, "").strip() for g in targets])
    prose = [a + " " + b if a != b else a for a, b in zip(*docs)]
    lookup = TfidfVectorizer(
        ngram_range=(1, 2), min_df=2, max_df=0.85, sublinear_tf=True, strip_accents="unicode"
    )
    lexical = lookup.fit_transform(prose)
    X["lex"] = K(lexical)
    tokenizer = AutoTokenizer.from_pretrained(str(A / "encoder"), local_files_only=True)
    encoder = AutoModel.from_pretrained(str(A / "encoder"), local_files_only=True).eval().to(DEVICE)
    em = []
    for group in docs:
        encoded = []
        with torch.inference_mode():
            for j in range(0, len(group), 64):
                tokens = tokenizer(
                    group[j : j + 64],
                    max_length=256,
                    padding=True,
                    truncation=True,
                    return_tensors="pt",
                ).to(DEVICE)
                z = encoder(**tokens).last_hidden_state
                keep = tokens["attention_mask"].float().unsqueeze(-1)
                m = (z * keep).sum(1) / keep.sum(1).clamp(min=1)
                encoded.append(torch.nn.functional.normalize(m, dim=1).cpu().numpy())
        vec = np.concatenate(encoded)
        vec[[not a.strip() for a in group]] = 0
        em.append(vec)
    X["facts"] = K(em[0] + em[1])
    go = {}
    for asp in "CFP":
        ids = [[] for g in targets]
        with (A / f"gene_ontology_{asp}.csv").open(encoding="utf8") as fp:
            for r in csv.DictReader(fp):
                if r["gene"] in ix and r["direct_class_label"]:
                    ids[ix[r["gene"]]].append(r["direct_class_label"])
        go[asp] = ids
        Z = TfidfVectorizer(binary=True, analyzer=lambda x: x, lowercase=False).fit_transform(ids)
        X["go_" + asp] = K(Z)
    X["go"] = 0.3 * X["go_C"] + 0.3 * X["go_F"] + 0.4 * X["go_P"]
    metadata = dict(
        has_genept=present,
        has_prose=np.array([bool(g.strip()) for g in prose]),
        has_go=np.array([any(go[c][i] for c in "CFP") for i in range(len(targets))]),
    )
    return X, metadata


def build():
    torch.set_num_threads(4)
    torch.manual_seed(SEED)
    assert js(LOCK)["plan"] == protocol()
    raw = TMP / "k562_filtered.h5ad"
    assert digest(raw) == js(T / "external_source.json")["sha256"]["h5ad"]
    X, genes, names = load_raw(raw)
    with np.load(TMP / "dataset.npz") as z:
        base = z["targets"].tolist()
        out = z["genes"]
        ctl = z["control_mean"]
    assert len(base) == 843
    targets = base + sorted(set(c.split("+")[0] for c in names if c != "ctrl") - set(base))
    assert len(set(targets)) == len(targets) == 1092
    registry = set(js(V / "tables/feature_assets.json")["mapping"])
    new = np.array([g not in registry for g in targets])
    pos = column_lookup(genes)
    pi = np.array([pos[g] for g in out])
    cols = np.array([pos.get(g, -1) for g in targets])
    ids, C, mu, var = controls(X, names)
    assert np.array_equal(mu[pi], ctl)
    ref = C[:, cols.clip(min=0)].toarray()
    ref[:, cols < 0] = 0
    tg = np.array(targets)[:, None] == out[None, :]
    Y, n, keep, labels = means(X, names, targets)
    assert len(keep) + len(ids) == len(names)
    resp = Y[:843, cols.clip(min=0)]
    resp[:, cols < 0] = 0.0
    del X, C
    Ks, covered = annotation_kernels(targets)
    tensors = ten(ref)
    stat = torch.stack(
        [tensors.mean(0).log1p(), (tensors > 0).double().mean(0), tensors.std(0).log1p()], 1
    )
    Ks["ctrl"] = flat_profile(tensors).cpu().numpy()
    np.savez(
        CAP,
        **Ks,
        stat=stat.cpu().numpy(),
        targets=targets,
        mask=tg,
        count=n[:843],
        resp=resp,
        y=Y[:843, pi],
        ctl=ctl,
    )
    evidence = W / "evidence/kb_index.npz"
    np.savez(
        evidence,
        targets=targets,
        output_genes=out,
        truth=Y[843:, pi],
        control_mean=ctl,
        counts=n,
        **covered,
        novel=new,
        mask=tg,
    )
    info = dict(
        lock=digest(LOCK),
        utc=utc(),
        inputs=digest(CAP),
        index=digest(evidence),
        coverage={k: [int(v[:843].sum()), int(v[843:].sum())] for k, v in covered.items()},
        novel=int(new[843:].sum()),
        train_cells=int(n[:843].sum()),
        test_cells=int(n[843:].sum()),
    )
    dump(T / "kb_input.json", info)
    print(info, flush=True)


def family(d, fit, q):
    avg, ex = vm.pred_family(d, fit, q)
    order = np.r_[fit, q]
    m = torch.as_tensor(d.mask[fit], device=DEVICE)
    y = (d.y[fit] - avg).masked_fill(m, 0.0)
    nt = len(fit)

    def view(n):
        J = vm.normalize(d.Ks[n], torch.as_tensor(fit, device=DEVICE))
        return J[order][:, order]

    def krr(k, pen):
        gram = k[:nt, :nt].clone()
        gram.diagonal().add_(pen * (d.count[fit].median() / d.count[fit]).clamp(0.33, 3))
        return k[nt:, :nt] @ torch.cholesky_solve(y, torch.linalg.cholesky(gram))

    lex, ft, pt, go = map(view, ["lex", "facts", "pt", "go"])
    ex["lex"] = krr(lex, 0.5)
    ex["text_sq"] = krr(0.4 * ft + 0.6 * ft.square(), 0.25)
    ex["lex_norm"] = krr(0.5 * lex + 0.5 * lex.square(), 0.18)
    ex["arena_mix"] = krr(0.35 * go + 0.3 * lex + 0.2 * ft + 0.15 * go * ft, 0.35)
    ex["arena_pt"] = krr(0.25 * pt + 0.20 * go + 0.15 * lex + 0.25 * ft + 0.15 * go * pt, 0.20)
    for name in ("go_F", "go_P", "go_C"):
        ex[name] = krr(view(name), 0.55)
    return avg, ex


def select(keys, arm):
    go = {"go", "local_go", "go2", "local_structure", "cross", "go_C", "go_F", "go_P"}
    prose = {"facts", "lex", "text_sq", "lex_norm"}
    pt = {"genept", "function", "poly", "neighbors", "local_func"}
    overlap = {"joint", "consensus", "arena_pt"}
    drop = {
        "complete": set(),
        "no_arena": go | prose | overlap | {"arena_mix"},
        "no_go": go | overlap | {"arena_mix"},
        "no_prose": prose | overlap | {"arena_mix"},
        "no_genept": pt | overlap,
        "no_response": {"response", "absresponse", "joint", "cross"},
    }
    assert drop[arm] <= set(keys)
    return sorted(set(keys) - drop[arm])


def fit_arm(d, arm):
    order = None
    rows = []
    S = 0
    R = 0
    for fit, q in d.folds():
        avg, ex = family(d, fit, q)
        names = select(ex, arm)
        if order is None:
            order = names
        assert order == names
        mask = torch.as_tensor(d.mask[q], device=DEVICE)
        ref = torch.where(mask, ten(vm.self_adjust(d, fit, q)), avg[None, :])
        X = torch.stack([ex[k].masked_fill(mask, 0.0) for k in order], dim=-1)
        rows.append((ref, X, d.y[q]))
        Z = X.flatten(0, 1)
        S = S + Z.T @ Z
        R = R + Z.T @ (d.y[q] - ref).ravel()
    S = S.cpu().numpy()
    R = R.cpu().numpy()
    pri = np.array([dict(genept=0.4, consensus=0.4, function=0.2).get(k, 0.0) for k in order])
    reg = 0.035 * max(np.trace(S) / len(order), 1.0e-9)
    F = np.linalg.cholesky(S + reg * np.eye(len(order)))
    coef = nnls(F.T, np.linalg.solve(F, R + reg * pri))[0]
    coef = coef / max(1.0, coef.sum() / 1.6)
    base = {"weights": dict(zip(order, coef.tolist()))}
    fitted = rk.train(d, rows, order, base)
    fit = np.arange(843)
    q = np.arange(843, 1092)
    avg, ex = family(d, fit, q)
    fix = vm.self_adjust(d, fit, q)

    def pred(model):
        return np.where(
            d.mask[q],
            fix,
            (avg + sum(ex[k] * v for k, v in model["weights"].items())).cpu().numpy(),
        )

    stack = pred(base)
    rank = pred(fitted)
    direct = np.where(d.mask[q], fix, (avg + ex["genept"]).cpu().numpy())
    return 0.5 * (stack + rank), stack, rank, direct, dict(stack=base, rank=fitted)


def run():
    assert js(LOCK)["plan"] == protocol()
    torch.set_num_threads(4)
    torch.manual_seed(SEED)
    input_info = js(T / "kb_input.json")
    assert digest(CAP) == input_info["inputs"] and digest(LOCK) == input_info["lock"]
    x = dict(np.load(CAP))
    d = object.__new__(Data)
    d.n = 843
    d.seed = SEED
    d.all = x["targets"].tolist()
    d.targets = d.all
    d.mask = x["mask"]
    d.Z = np.eye(1092)
    d.Zg = ten(d.Z)
    d.count = ten(x["count"])
    d.stat = ten(x["stat"])
    d.y = ten(x["y"])
    d.resp = ten(x["resp"])
    d.ctl = x["ctl"]
    kernels = {k: ten(x[k]) for k in ["pt", "facts", "go", "ctrl", "go_C", "go_F", "go_P", "lex"]}
    temp = TMP / "kb_runs"
    temp.mkdir(exist_ok=True)
    out = {}
    log = {}
    t = time.perf_counter()
    keys = list(METHODS) + [f"perm_{k:03d}" for k in range(NNULL)]
    for key in keys:
        f = temp / (key + ".npz")
        c = temp / (key + ".json")
        if c.exists():
            rec = js(c)
            assert rec["input"] == digest(T / "kb_input.json") and digest(f) == rec["sha"]
        else:
            tick = time.perf_counter()
            arm = key if key in METHODS else "complete"
            d.Ks = kernels.copy()
            if key not in METHODS:
                rng = np.random.default_rng(SEED + int(key.split("_")[1]))
                order = torch.as_tensor(rng.permutation(1092), device=DEVICE)
                for n in set(kernels) - {"pt", "ctrl"}:
                    d.Ks[n] = kernels[n].index_select(0, order).index_select(1, order)
            p, s, r, g, hist = fit_arm(d, arm)
            assert np.isfinite(p).all()
            if key == "complete":
                np.savez(
                    f,
                    complete=p,
                    stack=s,
                    rank=r,
                    genept=g,
                    mean=np.repeat(x["y"].mean(0)[None, :], 249, axis=0),
                )
            else:
                np.savez(f, **{key: p})
            rec = dict(
                utc=utc(),
                model=hist,
                input=digest(T / "kb_input.json"),
                sha=digest(f),
                time_s=time.perf_counter() - tick,
            )
            dump(c, rec)
            print(utc(), key, round(rec["time_s"], 2), "s", flush=True)
        log[key] = rec
        with np.load(f) as pred:
            for k in pred.files:
                out[k] = pred[k]
    dest = W / "evidence/kb_models.npz"
    np.savez(dest, **out)
    dump(
        T / "kb_complete.json",
        dict(
            utc=utc(),
            models=log,
            lock=digest(LOCK),
            index=input_info["index"],
            forecasts=digest(dest),
            input=digest(T / "kb_input.json"),
            seconds=time.perf_counter() - t,
        ),
    )
    print(utc(), "KB_DONE", flush=True)


if __name__ == "__main__":
    from layout import prepare_outputs

    prepare_outputs()
    mode = sys.argv[1]
    if mode == "freeze":
        assert not LOCK.exists()
        dump(LOCK, dict(utc=utc(), plan=protocol()))
        print("KB LOCK", digest(LOCK))
    elif mode == "build":
        build()
    elif mode == "fit":
        run()
    else:
        raise ValueError("freeze, build or fit")
