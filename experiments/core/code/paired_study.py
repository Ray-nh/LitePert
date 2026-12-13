"""Condition-level metrics and paired, condition-clustered bootstrap utilities."""

import csv
from pathlib import Path

import numpy as np
from scipy.spatial.distance import cdist


from core_paths import RUN as ROOT

TABLES = ROOT / "tables"
DATASETS = ("adamson", "norman", "replogle_rpe1_essential")
SEEDS = (1, 2, 3)
METRICS = ("mse", "delta_pearson", "pds", "de20_mse", "de20_delta_pearson")
RESERVED = {"truth", "control_mean", "de_idx", "conditions", "output_genes"}


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def labels(z):
    a = z["conditions"]
    require(a.ndim == 1 and a.dtype.kind in "US", "conditions must be a one-dimensional string array")
    names = [s.decode("utf-8") if isinstance(s, bytes) else str(s) for s in a]
    require(
        len(names) > 0 and all(names) and len(set(names)) == len(names),
        "Empty or duplicate condition names",
    )
    return names


def matrix(z, key, shape):
    arr = np.asarray(z[key], dtype=np.float64)
    require(arr.shape == shape and np.isfinite(arr).all(), f"{key} invalid dimensions or values")
    return arr


def rho(x, y):
    x = x - x.mean(axis=1, keepdims=True)
    y = y - y.mean(axis=1, keepdims=True)
    den = np.linalg.norm(x, axis=1) * np.linalg.norm(y, axis=1)
    return np.divide((x * y).sum(axis=1), den, out=np.full(len(x), np.nan), where=den > 1e-12)


def score(pred, y, ctrl, de):
    """Return an N by 5 metric array for one original split before resampling."""
    dp, dy = pred - ctrl, y - ctrl
    dist = cdist(dp, dy, metric="cityblock")
    correct = np.diag(dist)[:, None]
    mid = (dist < correct).sum(1) + ((dist == correct).sum(1) - 1) / 2
    idx = (np.arange(len(pred))[:, None], de)
    sq = (pred - y) ** 2
    return np.column_stack(
        (sq.mean(1), rho(dp, dy), 1 - mid / len(pred), sq[idx].mean(1), rho(dp[idx], dy[idx]))
    )


def unordered(name):
    return "+".join(sorted(name.split("+")))


def cluster_samples(splits, n_draws, seed, collapse=False):
    """Apply cluster multiplicities to sums and valid counts across all methods, metrics and splits."""
    key = unordered if collapse else str
    pool = sorted({key(c) for names, _ in splits for c in names})
    size = len(pool)
    lookup = {name: i for i, name in enumerate(pool)}
    sums = np.zeros((size, len(splits), 2, len(METRICS)))
    counts = np.zeros_like(sums)
    for s, (names, scores) in enumerate(splits):
        index = [lookup[key(c)] for c in names]
        np.add.at(sums[:, s], index, np.nan_to_num(scores, nan=0.0))
        np.add.at(counts[:, s], index, np.isfinite(scores))
    # Use np.add.at to retain both rows when two records belong to one cluster.
    both = np.concatenate((sums, counts), axis=-1).reshape(size, -1)
    rng = np.random.default_rng(seed)
    samples = np.empty((n_draws, 2, len(METRICS)))
    start = rejected = 0
    while start < n_draws:
        b = min(512, n_draws - start)
        chosen = rng.integers(size, size=(b, size))
        chosen += np.arange(b)[:, None] * size
        weights = np.bincount(chosen.ravel(), minlength=b * size).reshape(b, size)
        result = (weights @ both).reshape(b, len(splits), 2, 2 * len(METRICS))
        numerator, denominator = np.split(result, 2, axis=-1)
        valid = (denominator > 0).all(axis=(1, 2, 3))
        num = int(valid.sum())
        rejected += b - num
        require(rejected < n_draws, "Too many draws with empty partitions")
        samples[start : start + num] = (numerator[valid] / denominator[valid]).mean(axis=1)
        start += num
    return samples, size, rejected


def effects(values):
    """Differences are first minus second. Compute relative changes from the ratio of means."""
    first, second = values[..., 0, :], values[..., 1, :]
    require((second[..., 0] > 0).all(), "Relative gain is undefined at zero reference MSE")
    pct = 100 * (1 - first[..., 0] / second[..., 0])
    return np.concatenate((first - second, pct[..., None]), axis=-1)


def summary_rows(dataset, studies, methods, args):
    # Sample each dataset independently. Give each dataset one third of the overall weight.
    seed_means = np.concatenate([st["seeds"] for st in studies])
    point = seed_means.mean(0)
    estimate = effects(point)
    individual = effects(seed_means)
    intervals = []
    for field in ("raw", "merged"):
        draws = np.mean([st[field][0] for st in studies], axis=0)
        intervals.append(np.quantile(effects(draws), [0.025, 0.975], axis=0))
    for j, metric in enumerate((*METRICS, "mse_reduction_pct")):
        ratio = metric == "mse_reduction_pct"
        k = 0 if ratio else j
        higher = metric not in ("mse", "de20_mse")
        yield dict(
            dataset=dataset,
            first=methods[0],
            second=methods[1],
            metric=metric,
            first_mean=point[0, k],
            second_mean=point[1, k],
            contrast="100*(1-first_MSE/second_MSE)" if ratio else "first-second",
            estimate=estimate[j],
            ci_low=intervals[0][0, j],
            ci_high=intervals[0][1, j],
            unordered_ci_low=intervals[1][0, j],
            unordered_ci_high=intervals[1][1, j],
            better_if="positive" if higher else "negative",
            improved_splits=int((individual[:, j] * (1 if higher else -1) > 0).sum()),
            n_splits=len(seed_means),
            n_rows=sum(st["n_rows"] for st in studies),
            clusters=sum(st["raw"][1] for st in studies),
            unordered_clusters=sum(st["merged"][1] for st in studies),
            resamples=args.reps,
            rng_seed=args.seed,
            confidence=0.95,
            empty_redraws=sum(st["raw"][2] for st in studies),
            unordered_empty_redraws=sum(st["merged"][2] for st in studies),
            uncertainty="condition composition only; fixed models, splits and PDS pools",
        )


def write_table(path, rows):
    with path.open("x", newline="", encoding="utf-8-sig") as f:
        out = csv.DictWriter(f, fieldnames=rows[0].keys())
        out.writeheader()
        out.writerows(rows)
