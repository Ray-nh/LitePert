"""Audit target holdouts with NumPy and SciPy.

Compute PDS over each test pool. Weight averages by test condition count.
A denominator <= 1e-12 yields NaN. Omit groups with no defined correlation.
"""

import csv
from pathlib import Path

import numpy as np
from scipy.spatial.distance import cdist


from core_paths import RUN as ROOT

INPUT = ROOT / "evidence" / "cold"
TABLES = ROOT / "tables"
EXPECTED = {"adamson": 81, "norman": 230, "replogle_rpe1_essential": 1534}
FOLDS = range(5)
BUDGETS = ("full", "half")
MODELS = ("mean", "genept", "stack", "rank")
METRICS = ("mse", "delta_pearson", "pds")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def strings(z, key):
    a = z[key]
    require(
        a.ndim == 1 and a.size and a.dtype.kind in "US",
        f"{key} must be a nonempty one-dimensional string array",
    )
    names = [v.decode("utf-8") if isinstance(v, bytes) else str(v) for v in a]
    require(all(v.strip() == v and v for v in names), f"{key} contains empty or untrimmed names")
    return names


def conditions(z, key):
    # Sort targets for verification only. Preserve the matrix row order.
    values = set()
    for name in strings(z, key):
        targets = tuple(sorted(name.split("+")))
        require(all(t and t == t.strip() for t in targets), f"{key} malformed target {name!r}")
        if key == "conditions":
            require("ctrl" not in targets, f"Noncanonical test condition {name!r}")
        require(targets not in values, f"{key} duplicate condition {name!r}")
        values.add(targets)
    return values


def check_split(z, seen):
    genes = strings(z, "output_genes")
    require(len(genes) == 1000, "output_genes must contain 1000 entries")
    held = strings(z, "heldout")
    require(
        len(set(held)) == len(held) and all("+" not in t and t != "ctrl" for t in held),
        "heldout must contain unique individual targets",
    )
    held = set(held)
    test = conditions(z, "conditions")
    train = {budget: conditions(z, f"train_{budget}") for budget in BUDGETS}
    for budget, names in train.items():
        leak = {t for c in names for t in c if t in held}
        require(not leak, f"train_{budget} includes held-out targets {sorted(leak)[:5]}")
    require(train["half"] <= train["full"], "train_half must be a subset of train_full")
    bad = [c for c in test if held.isdisjoint(c)]
    require(not bad, f"Test conditions without held-out targets {bad[:5]}")
    overlap = seen & test
    require(not overlap, f"Repeated test conditions across partitions {sorted(overlap)[:5]}")
    seen.update(test)
    return len(test), len(held), {k: len(v) for k, v in train.items()}


def matrix(z, name, shape):
    a = z[name]
    require(a.shape == shape and a.dtype.kind in "iuf", f"{name} must be a real array of shape {shape}")
    a = np.asarray(a, dtype=np.float64)
    require(np.isfinite(a).all(), f"{name} has nonfinite values")
    return a


def score(pred, truth, ctrl):
    """Match the first three paired_study metrics. PDS uses zero-based midranks."""
    mse = ((pred - truth) ** 2).mean(axis=1)
    x, y = pred - ctrl, truth - ctrl
    distance = cdist(x, y, metric="cityblock")
    correct = np.diag(distance)[:, None]
    rank = (distance < correct).sum(axis=1) + ((distance == correct).sum(axis=1) - 1) / 2
    pds = 1 - rank / len(truth)
    x -= x.mean(axis=1, keepdims=True)
    y -= y.mean(axis=1, keepdims=True)
    den = np.linalg.norm(x, axis=1) * np.linalg.norm(y, axis=1)
    valid = den > 1e-12
    rho = (x * y).sum(axis=1)[valid] / den[valid]
    return dict(
        mse=mse.mean(),
        delta_pearson=rho.mean() if rho.size else np.nan,
        pds=pds.mean(),
        n_pearson=rho.size,
    )


def read_fold(dataset, fold, seen):
    path = INPUT / f"{dataset}_{fold}.npz"
    rows = []
    try:
        with np.load(path, allow_pickle=False) as z:
            n, n_held, sizes = check_split(z, seen)
            truth = matrix(z, "truth", (n, 1000))
            ctrl = matrix(z, "control_mean", (1000,))
            for budget in BUDGETS:
                for model in MODELS:
                    pred = matrix(z, f"{budget}_{model}", truth.shape)
                    rows.append(
                        dict(
                            dataset=dataset,
                            fold=fold,
                            budget=budget,
                            model=model,
                            n=n,
                            n_train=sizes[budget],
                            n_heldout=n_held,
                            **score(pred, truth, ctrl),
                        )
                    )
    except (KeyError, ValueError) as exc:
        raise ValueError(f"{path.name} failed verification. {exc}") from exc
    return rows


def pool(rows):
    weights = np.array([r["n"] for r in rows])
    result = dict(n=int(weights.sum()), n_pearson=sum(r["n_pearson"] for r in rows))
    for key in METRICS:
        values = np.array([r[key] for r in rows])
        valid = np.isfinite(values)
        result[key] = np.average(values[valid], weights=weights[valid]) if valid.any() else np.nan
    return result


def summarize(rows):
    index = {(r["dataset"], r["budget"], r["model"], r["fold"]): r for r in rows}
    summaries, gains = [], []
    for dataset in EXPECTED:
        for budget in BUDGETS:
            folds = {m: [index[dataset, budget, m, f] for f in FOLDS] for m in MODELS}
            means = {m: pool(records) for m, records in folds.items()}
            for model in MODELS:
                summaries.append(dict(dataset=dataset, budget=budget, model=model, **means[model]))
            rank, ref = means["rank"], means["genept"]
            pct = 100 * (1 - rank["mse"] / ref["mse"]) if ref["mse"] > 0 else np.nan
            gain = dict(
                dataset=dataset,
                budget=budget,
                n=rank["n"],
                n_folds=len(FOLDS),
                mse_reduction_pct=pct,
                delta_pearson_gain=rank["delta_pearson"] - ref["delta_pearson"],
                pds_gain=rank["pds"] - ref["pds"],
            )
            for metric in METRICS:
                diff = np.array([a[metric] - b[metric] for a, b in zip(folds["rank"], folds["genept"])])
                gain[metric + "_wins"] = int(np.sum(diff < 0 if metric == "mse" else diff > 0))
                gain[metric + "_valid_folds"] = int(np.isfinite(diff).sum())
            gains.append(gain)
    return summaries, gains


def write_table(name, rows):
    with (TABLES / name).open("x", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    rows = []
    for dataset, expected in EXPECTED.items():
        seen = set()
        for fold in FOLDS:
            rows.extend(read_fold(dataset, fold, seen))
        require(
            len(seen) == expected, f"{dataset} expected {expected} test conditions, found {len(seen)}"
        )
    summaries, gains = summarize(rows)
    TABLES.mkdir(exist_ok=True)
    write_table("cold_folds.csv", rows)
    write_table("cold_summary.csv", summaries)
    write_table("cold_gains.csv", gains)
    print(f"PASS 15 folds, {sum(EXPECTED.values())} test conditions, {len(rows)} scores")
    print("rank vs genept | MSE reduction | delta Pearson gain | PDS gain | wins/valid folds")
    for r in gains:
        wins = " ".join(f"{r[m + '_wins']}/{r[m + '_valid_folds']}" for m in METRICS)
        print(
            f"{r['dataset']} {r['budget']} | {r['mse_reduction_pct']:+.3f}% | "
            f"{r['delta_pearson_gain']:+.6f} | {r['pds_gain']:+.6f} | {wins}"
        )


if __name__ == "__main__":
    main()
