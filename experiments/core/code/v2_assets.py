"""Projection-free, expression-free similarity matrices from documented local resources."""

if not __debug__:
    raise RuntimeError("Run without -O or -OO to keep protocol checks enabled.")


import hashlib, json, os, collections
from pathlib import Path
from functools import lru_cache
import numpy as np
from scipy import sparse

from core_paths import CORE as O, INPUTS as B, RUN, initialize_run, input_stamp

T = RUN / "tables"
P = RUN / "pred"
A = B / "data/mechanism_v1/assets"


def sha(p):
    with open(p, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def js(p):
    return json.loads(p.read_text(encoding="utf8"))


def dump(p, obj, *, mode="w"):
    content = json.dumps(obj, ensure_ascii=False, allow_nan=False, sort_keys=True, indent=2)
    with p.open(mode, encoding="utf-8") as file:
        file.write(content)


def write_record(p, obj):
    dump(p, obj, mode="x")


def save_arrays(path, **arrays):
    with path.open("xb") as file:
        np.savez(file, **arrays)


def norm(x):
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-10)


def build():
    stamp = input_stamp()
    files = {
        "data/functional_prior_v1/target_bank.npz": "a36c0e4669af5f2544223c3c050bc5bc5654f87ee14cad21739282fbc44e7c89",
        "data/functional_prior_v1/manifest.json": "1da75bfdd9abd8fcf75d150103857e4e18789f052312536e686739cfd58c03e0",
        "data/mechanism_v1/assets/target_go_annotations.jsonl": "edf7a806e9eae4636fcd834176a7474618215b047835f9bd15b142e3879c02db",
        "data/mechanism_v1/assets/go_ontology_index.json": "cf22560cd8dbde9adeab8a4e3c78c143279e6851f971991a816cd9c3b396d807",
        "data/mechanism_v1/fact_bank.npz": "8da005ac05da3321902f15e3b99e5ff2335a656252fbb161c0fe08a053c38daf",
    }
    # For new input banks, supply SHA-256 values explicitly rather than disabling checks.
    custom = B / "asset_hashes.json"
    if custom.is_file():
        expected = js(custom)
        if set(expected) != set(files):
            raise ValueError("asset_hashes.json must contain exactly the five asset paths")
        files = expected
    for f, h in files.items():
        if sha(B / f) != h:
            raise ValueError("Asset hash mismatch: " + f)
    genept = np.load(B / "data/functional_prior_v1/target_bank.npz")
    syms = genept["canonical_symbols"].tolist()
    aliases = js(B / "data/functional_prior_v1/manifest.json")["bundles"]
    mapping = {}
    for name, record in aliases.items():
        for item in record["input_target_rows"]:
            key = item["dataset_gene"]
            row = item["bank_row"]
            if type(row) is not int or not 0 <= row < len(syms) or syms[row] != item["canonical_symbol"]:
                raise ValueError(f"Invalid bank row for {key} in {name}")
            previous = mapping.setdefault(key, row)
            if previous != row:
                raise ValueError(f"Conflicting bank rows for {key}: {previous} and {row}")
    facts = np.load(B / "data/mechanism_v1/fact_bank.npz")
    assert syms == facts["canonical_symbols"].tolist()
    z = facts["canonical_vectors"].astype("float64")
    mask = facts["mask"][None, :, :, None]
    text = norm((z * mask).sum(axis=(0, 2)))
    tags = collections.defaultdict(set)
    with (A / "target_go_annotations.jsonl").open(encoding="utf-8") as file:
        for line in file:
            r = json.loads(line)
            if r["unqualified_gene_level"]:
                tags[r["gene"]].add(r["go_id"])
    index = js(A / "go_ontology_index.json")["terms"]

    @lru_cache(None)
    def closure(g):
        if g not in index or index[g]["obsolete"]:
            return frozenset()
        return frozenset([g]).union(*(closure(u) for u in index[g]["safe_grouping_parents"]))

    vocab = {}

    def gram(expand):
        rows = []
        cols = []
        for i, g in enumerate(syms):
            tok = tags[g] if not expand else set().union(*(closure(k) for k in tags[g]))
            for k in sorted(tok):
                rows.append(i)
                cols.append(vocab.setdefault(k, len(vocab)))
        X = sparse.csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(len(syms), len(vocab)))
        w = np.log((1 + len(syms)) / (1 + X.sum(0).A1))
        X = X.multiply(np.sqrt(np.maximum(w, 0))).tocsr()
        X = sparse.diags(1 / np.maximum(np.sqrt(X.multiply(X).sum(1).A1), 1e-10)) @ X
        return (X @ X.T).toarray()

    direct = gram(False)
    prop = gram(True)
    x = genept["normalized_vectors"].astype("float64")
    store = {"pt": x @ x.T, "go": 0.5 * direct + 0.5 * prop, "facts": text @ text.T}
    report = {"files": files, "n": len(syms), "mapping": mapping, "active_genes": {}}
    for k, v in store.items():
        assert np.isfinite(v).all()
        report["active_genes"][k] = int(np.sum(np.diag(v) > 1e-5))
    if stamp != input_stamp():
        raise RuntimeError("Inputs changed while building feature assets.")
    initialize_run()
    report["input_stamp"] = stamp
    save_arrays(P / "similarity.npz", **store)
    report.update(sha=sha(P / "similarity.npz"), script=sha(Path(__file__)))
    write_record(T / "feature_assets.json", report)
    print(report["active_genes"], report["sha"])


if __name__ == "__main__":
    build()
