"""CPU analysis of local LitePert extension predictions.

The model scripts write arrays. This independent step prints only aggregates.
"""

from __future__ import annotations
import argparse
import json
import os
from pathlib import Path

import numpy as np
from scipy.spatial.distance import cdist

JOINT = ("neural300", "prior300", "base", "mv300", "mv8", "joint300", "joint8", "prior8")
FACTOR = ("none", "annotation", "reference", "both")
PAIRS = {
    "joint": (
        ("joint8", "neural300"),
        ("joint8", "joint300"),
        ("joint8", "mv300"),
        ("joint8", "mv8"),
        ("joint8", "base"),
        ("joint300", "mv300"),
        ("prior300", "neural300"),
        ("prior8", "prior300"),
    ),
    "factor": (
        ("both", "reference"),
        ("both", "annotation"),
        ("annotation", "none"),
        ("reference", "none"),
    ),
    "reverse": (
        ("both", "annotation"),
        ("both", "reference"),
        ("annotation", "none"),
        ("reference", "none"),
    ),
    "kb": (("complete", "no_arena"),),
    "unmatched": (("complete", "no_arena"),),
    "transfer": (("transfer", "base"), ("transfer", "shuffle")),
}


def check(ok, message):
    if not ok:
        raise ValueError(message)


def pearson(x, y):
    a = x - x.mean(axis=1, keepdims=True)
    b = y - y.mean(axis=1, keepdims=True)
    denom = np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1)
    return np.divide((a * b).sum(axis=1), denom, where=denom > 1e-12, out=np.full(len(x), np.nan))


def metrics(pred, truth, control):
    """One score per test target. Columns are shared by all targets in the fold."""
    x, y = pred - control, truth - control
    distances = cdist(x, y, metric="cityblock")
    own = distances.diagonal()[:, None]
    rank = (distances < own).sum(1) + 0.5 * ((distances == own).sum(1) - 1)
    mse = np.square(pred - truth).mean(axis=1)
    return np.column_stack((mse, pearson(x, y), 1.0 - rank / len(pred)))


def reductions(losses, study, budget="all", draws=10000):
    """Shared target resamples. Fit parameters, folds and retrieval pools are fixed."""
    names = list(losses)
    X = np.column_stack([losses[k] for k in names])
    n = len(X)
    check(draws > 0 and n and np.isfinite(X).all() and (X >= 0).all(), "Invalid bootstrap input")
    seed = {"kb": [20261213, 0, 1], "unmatched": [20261214, 1]}.get(study, 121226)
    rng = np.random.default_rng(seed)
    pieces = []
    for start in range(0, draws, 500):
        size = min(500, draws - start)
        if study == "kb":
            ids = rng.integers(n, size=(size, n)) + np.arange(size)[:, None] * n
            count = np.bincount(ids.ravel(), minlength=size * n).reshape(size, n)
        else:
            count = rng.multinomial(n, np.full(n, 1 / n), size=size)
        pieces.append((count @ X) / n)
    means = dict(zip(names, np.vstack((X.mean(axis=0), *pieces)).T))
    result = []
    for a, b in PAIRS[study]:
        check((means[b] > 0).all(), "Undefined relative MSE")
        relative = 100 * (1 - means[a] / means[b])
        row = {
            "first": a,
            "second": b,
            "reduction_pct": float(relative[0]),
            "ci_95": np.quantile(relative[1:], [0.025, 0.975]).tolist(),
        }
        # Two primary edges share a family in the forward design. The reverse
        # family couples reference transfer with the RPE1-only annotation test.
        if budget == "all" and (
            (study == "factor" and a == "both")
            or (study == "reverse" and (a, b) == ("both", "annotation"))
            or study == "unmatched"
        ):
            row["ci_97_5"] = np.quantile(relative[1:], [0.0125, 0.9875]).tolist()
        result.append(row)
    return result


def timing(root):
    """Sum the medians of three complete synchronized blocks per fold."""
    sums = {a: 0.0 for a in JOINT}
    for f in range(5):
        rows = json.loads((root / "tables" / f"joint_{f}.json").read_bytes())["rows"]
        check(len(rows) == len(JOINT) * 3, "Incomplete timing record")
        for a in JOINT:
            values = [r for r in rows if r["method"] == a]
            check(sorted(r["rep"] for r in values) == [0, 1, 2], "Missing arm repetition")
            check(all(r["fold"] == f and r["ns"] > 0 for r in values), "Invalid timing")
            sums[a] += float(np.median([r["ns"] for r in values])) / 1e9
    return sums


def read_scores(root, study, budget):
    evidence = root / "evidence"
    index = {
        "reverse": "reverse/index.npz",
        "unmatched": "reverse/index.npz",
        "kb": "kb_index.npz",
    }.get(study, "k562_index.npz")
    with np.load(evidence / index, allow_pickle=False) as data:
        control = data["control_mean"]
        truth = data["truth"]
        if study in ("kb", "unmatched"):
            if study == "unmatched":
                truth = truth[843:]
            check(truth.shape == ((249 if study == "kb" else 691), 1000), "Wrong unmatched panel")
            source = "kb_models.npz" if study == "kb" else "reverse/unmatched.npz"
            with np.load(evidence / source, allow_pickle=False) as raw:
                return {k: metrics(raw[k], truth, control) for k in ("complete", "no_arena")}
        F = data["fold"]
        order = data["train_rank"]
    check(F.shape == (5, 843) and ((F == 2).sum(axis=0) == 1).all(), "Invalid fold assignment")
    check(
        truth.shape[0] >= 843 and truth.shape[1:] == control.shape == (1000,),
        "Invalid expression panel",
    )
    names = {
        "factor": FACTOR,
        "reverse": FACTOR + ("wrong_reference",),
        "joint": JOINT,
        "transfer": ("base", "transfer", "shuffle"),
    }[study]
    result = {k: np.empty((843, 3)) for k in names}
    for f, split in enumerate(F):
        test = np.flatnonzero(split == 2)
        path = {"joint": f"joint_{f}.npz", "reverse": f"reverse/{f}_{budget}.npz"}.get(
            study, f"{study}_{f}_{budget}.npz"
        )
        with np.load(evidence / path, allow_pickle=False) as raw:
            check(np.array_equal(test, raw["test"]), "Test rows do not match the source registry")
            if study != "joint":
                train = np.flatnonzero(split == 0)
                ranked = train[np.argsort(order[f, train])]
                size = int(len(ranked) * {"all": 1.0, "30": 0.30, "10": 0.10}[budget])
                check(
                    np.array_equal(raw["train"], np.sort(ranked[:size])), "Training subset changed"
                )
            for name in names:
                pred = (
                    (raw[name + "_stack"] + raw[name + "_rank"]) * 0.5
                    if study == "transfer"
                    else raw[name]
                )
                check(
                    pred.shape == (len(test), 1000) and np.isfinite(pred).all(),
                    "Invalid prediction",
                )
                result[name][test] = metrics(pred, truth[test], control)
    return result


def report(root, study, budget="all", draws=10000):
    if study in ("joint", "kb", "unmatched") and budget != "all":
        raise ValueError("This experiment uses all training targets")
    scores = read_scores(root, study, budget)
    summary = {}
    for k, a in scores.items():
        check(np.isfinite(a[:, [0, 2]]).all() and np.isfinite(a[:, 1]).any(), "Invalid metric")
        summary[k] = dict(
            mse=float(a[:, 0].mean()),
            delta_pearson=float(np.nanmean(a[:, 1])),
            pds=float(a[:, 2].mean()),
            n_test=len(a),
        )
    comparisons = reductions({k: v[:, 0] for k, v in scores.items()}, study, budget, draws)
    out = dict(study=study, budget=budget, summary=summary, comparisons=comparisons, draws=draws)
    if study == "joint":
        times = timing(root)
        for k, elapsed in times.items():
            summary[k]["sum_fold_median_s"] = elapsed
        for c in comparisons:
            c["speedup"] = times[c["second"]] / times[c["first"]]
    if study == "kb":
        observed = summary["complete"]["mse"]
        with np.load(root / "evidence" / "kb_index.npz", allow_pickle=False) as data:
            truth = data["truth"]
        with np.load(root / "evidence" / "kb_models.npz", allow_pickle=False) as raw:
            losses = np.array(
                [np.square(raw[f"perm_{i:03d}"] - truth).mean(1).mean() for i in range(99)]
            )
        check(np.isfinite(losses).all(), "Invalid permutation score")
        count = int((losses <= observed).sum())
        out["permutation"] = dict(n=99, at_or_below_observed=count, p=(1 + count) / 100)
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", choices=tuple(PAIRS))
    parser.add_argument("--budget", choices=("all", "30", "10"), default="all")
    parser.add_argument("--draws", type=int, default=10000)
    parser.add_argument(
        "--root",
        type=Path,
        default=Path(
            os.environ.get("LITEPERT_EXTENSION_OUT", Path(__file__).resolve().parent / "runs")
        ),
    )
    args = parser.parse_args()
    print(
        json.dumps(
            report(args.root, args.study, args.budget, args.draws), allow_nan=False, indent=2
        )
    )


if __name__ == "__main__":
    main()
