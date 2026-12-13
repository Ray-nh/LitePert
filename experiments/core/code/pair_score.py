"""Audit ten repetitions of Norman pair holdouts with measured singles.

Use one PDS pool per test group and weight groups by pair count.
Weight repetitions equally. Bootstrap the 128 pairs with replacement.
Share multiplicities across repetitions and methods. Keep PDS ranks fixed.
Percentile intervals describe uncertainty in pair composition only.
"""

import csv
from pathlib import Path

import numpy as np
from scipy.spatial.distance import cdist


from core_paths import RUN as ROOT

EVIDENCE = ROOT / "evidence"
TABLES = ROOT / "tables"
N, NS, G, R, K = 128, 102, 1000, 10, 5
MODELS = ("mean", "additive", "calibrated", "functional", "residual", "no_function")
METRICS = ("mse", "delta_pearson", "pds")
EFFECTS = ("mse_reduction_pct", "delta_pearson_gain", "pds_gain")
TOL, REPS, SEED = 1e-7, 10000, 20261212


def require(ok, message):
    if not ok:
        raise ValueError(message)


def strings(z, field, size=None):
    a = z[field]
    require(
        a.ndim == 1 and a.dtype.kind in "US" and (size is None or len(a) == size),
        f"{field} string array shape mismatch",
    )
    names = [x.decode("utf8") if isinstance(x, bytes) else str(x) for x in a]
    require(
        len(names) == len(set(names)) and all(x and x == x.strip() for x in names),
        f"{field} empty, untrimmed or duplicate identifiers",
    )
    return names


def matrix(z, name, shape):
    a = z[name]
    require(a.shape == shape and a.dtype.kind in "fiu", f"{name} must be a real array of shape {shape}")
    a = np.asarray(a, dtype=np.float64)
    require(np.isfinite(a).all(), f"{name} has nonfinite values")
    return a


def verify(name, observed, expected):
    error = np.max(np.abs(observed - expected))
    require(error <= TOL, f"{name} maximum absolute error {error:.12g}")
    return float(error)


def key(name):
    targets = tuple(sorted(name.split("+")))
    require(
        len(targets) in (1, 2)
        and len(set(targets)) == len(targets)
        and all(x and x.strip() == x and x != "ctrl" for x in targets),
        f"Invalid condition {name}",
    )
    return targets


def reference():
    """Pool five target holdouts by unordered target set. Check output order and controls."""
    pool = {}
    for k in range(K):
        with np.load(EVIDENCE / "cold" / f"norman_{k}.npz", allow_pickle=False) as z:
            names = strings(z, "conditions")
            truth = matrix(z, "truth", (len(names), G))
            genes = strings(z, "output_genes", G)
            ctrl = matrix(z, "control_mean", (G,))
            if k == 0:
                basis, control = genes, ctrl
            else:
                require(genes == basis, f"Inconsistent output gene order in target holdout {k}")
                verify(f"Target holdout {k} controls", ctrl, control)
            for name, y in zip(names, truth):
                c = key(name)
                require(c not in pool, f"Duplicate test condition in target holdouts {name}")
                pool[c] = y
    require(
        len(pool) == N + NS and sum(len(c) == 1 for c in pool) == NS,
        "Expected 102 singles and 128 pairs in pooled target holdouts",
    )
    return pool, basis, control


def read_data():
    pool, genes, control = reference()
    with np.load(EVIDENCE / "pair_study.npz", allow_pickle=False) as z:
        pairs = [key(x) for x in strings(z, "conditions", N)]
        singles = strings(z, "singles", NS)
        require(
            all(len(p) == 2 for p in pairs)
            and len(set(pairs)) == N
            and set(pairs) == {c for c in pool if len(c) == 2},
            "Pair mismatch against pooled target holdouts",
        )
        require(
            {(x,) for x in singles} == {c for c in pool if len(c) == 1},
            "Single mismatch against pooled target holdouts",
        )
        require(all(t in singles for p in pairs for t in p), "Missing single for a component of a pair")
        if "output_genes" in z:
            require(strings(z, "output_genes", G) == genes, "Invalid output gene order")
        y = matrix(z, "truth", (N, G))
        ctrl = matrix(z, "control_mean", (G,))
        single_y = matrix(z, "single_means", (NS, G))
        verify("Pair truth", y, np.stack([pool[p] for p in pairs]))
        verify("Single truth", single_y, np.stack([pool[x,] for x in singles]))
        verify("Mean control", ctrl, control)
        fold = z["fold"]
        require(
            fold.shape == (R, N)
            and fold.dtype.kind in "iu"
            and all(set(row) == set(range(K)) for row in fold),
            "Each pair must have one test group ID from 0 to 4 in each repetition",
        )
        predictions = {name: matrix(z, name, (R, N, G)) for name in MODELS}
    single_map = dict(zip(singles, single_y))
    additive = np.stack([single_map[a] + single_map[b] - ctrl for a, b in pairs])
    return y, ctrl, fold, additive, predictions


def scores(pred, truth, ctrl):
    """Return MSE, delta Pearson and within-group PDS for each pair."""
    mse = np.mean((pred - truth) ** 2, axis=1)
    x, y = pred - ctrl, truth - ctrl
    distances = cdist(x, y, metric="cityblock")
    correct = np.diag(distances)[:, None]
    rank = (distances < correct).sum(1) + ((distances == correct).sum(1) - 1) / 2
    pds = 1 - rank / len(truth)
    x -= x.mean(1, keepdims=True)
    y -= y.mean(1, keepdims=True)
    den = np.linalg.norm(x, axis=1) * np.linalg.norm(y, axis=1)
    rho = np.divide((x * y).sum(1), den, out=np.full(len(x), np.nan), where=den > 1e-12)
    return np.column_stack([mse, rho, pds])


def evaluate(y, ctrl, fold, additive, predictions):
    values = np.full((R, N, len(MODELS), len(METRICS)), np.nan)
    rows = []
    for r in range(R):
        for k in range(K):
            test = fold[r] == k
            train = ~test
            mu_x = additive[train].mean(0)
            mu_y = y[train].mean(0)
            x, target = additive[train] - mu_x, y[train] - mu_y
            w = (x * target).sum() / ((x * x).sum() + 0.01)
            expected = {
                "mean": mu_y[None, :],
                "additive": additive[test],
                "calibrated": mu_y + w * (additive[test] - mu_x),
            }
            for j, name in enumerate(MODELS):
                prediction = predictions[name][r, test]
                error = (
                    verify(f"{name} repetition {r+1} group {k}", prediction, expected[name])
                    if name in expected
                    else ""
                )
                vals = scores(prediction, y[test], ctrl)
                values[r, test, j] = vals
                valid = np.isfinite(vals[:, 1])
                rows.append(
                    dict(
                        dataset="norman",
                        repeat=r + 1,
                        fold=k,
                        model=name,
                        n=int(test.sum()),
                        n_train=int(train.sum()),
                        n_pearson=int(valid.sum()),
                        mse=vals[:, 0].mean(),
                        delta_pearson=vals[valid, 1].mean() if valid.any() else np.nan,
                        pds=vals[:, 2].mean(),
                        calibration_w=w if name == "calibrated" else "",
                        baseline_max_abs_error=error,
                    )
                )
    require(
        len(rows) == R * K * len(MODELS) and np.isfinite(values[..., [0, 2]]).all(),
        "Incomplete within-group metrics",
    )
    return rows, values


def pool(values, fold, weights):
    """Weight groups by size within a repetition. Omit groups with no defined correlation."""
    # With complete metrics this directly weights every pair by its draw count.
    total = weights.sum(axis=1)[:, None, None, None]
    result = np.einsum("bn,rnmj->brmj", weights, np.nan_to_num(values), optimize=True) / total
    if not np.isfinite(values[..., 1]).all():
        for r in range(R):
            for j in range(len(MODELS)):
                rho = values[r, :, j, 1]
                if np.isfinite(rho).all():
                    continue
                numer = np.zeros(len(weights))
                denom = np.zeros(len(weights))
                for k in range(K):
                    idx = fold[r] == k
                    good = idx & np.isfinite(rho)
                    size = weights[:, idx].sum(1)
                    valid_n = weights[:, good].sum(1)
                    present = valid_n > 0
                    subtotal = weights[:, good] @ rho[good]
                    numer[present] += size[present] * subtotal[present] / valid_n[present]
                    denom[present] += size[present]
                result[:, r, j, 1] = np.divide(
                    numer, denom, out=np.full(len(weights), np.nan), where=denom > 0
                )
    return result


def effects(x):
    """Use a ratio of aggregate errors. Positive values favor the residual model."""
    ref = x[..., [i for i, name in enumerate(MODELS) if name != "residual"], :]
    focal = np.expand_dims(x[..., MODELS.index("residual"), :], axis=-2)
    require((ref[..., 0] > 0).all(), "Relative gain is undefined at zero reference MSE")
    diff = focal - ref
    diff[..., 0] = 100 * (1 - focal[..., 0] / ref[..., 0])
    return diff


def summarize(values, fold):
    per_round = pool(values, fold, np.ones((1, N)))[0]
    require(np.isfinite(per_round).all(), "Some metrics are undefined for an entire repetition")
    means = per_round.mean(axis=0)
    summary = []
    for i, name in enumerate(MODELS):
        row = dict(dataset="norman", model=name, n=N, n_repeats=R, folds_per_repeat=K)
        for j, metric in enumerate(METRICS):
            row[metric] = means[i, j]
            row[metric + "_repeat_sd"] = per_round[:, i, j].std(ddof=1)
        summary.append(row)
    estimates, rounds = effects(means), effects(per_round)
    rng = np.random.default_rng(SEED)
    # Share the same 128 sampled pairs across models and repetitions.
    draws = []
    for start in range(0, REPS, 500):
        counts = rng.multinomial(N, np.full(N, 1 / N), size=min(500, REPS - start))
        draws.append(effects(pool(values, fold, counts).mean(axis=1)))
    draws = np.concatenate(draws, axis=0)
    require(np.isfinite(draws).all(), "Undefined bootstrap metrics prevent interval estimation")
    lower, upper = np.quantile(draws, [0.025, 0.975], axis=0)
    gains = []
    for j, name in enumerate(m for m in MODELS if m != "residual"):
        row = dict(
            dataset="norman",
            first="residual",
            second=name,
            n_clusters=N,
            n_repeats=R,
            bootstrap_reps=REPS,
            rng_seed=SEED,
            confidence=0.95,
            scope="combination composition only; fixed models, folds and PDS pools",
        )
        for k, label in enumerate(EFFECTS):
            row[label] = estimates[j, k]
            row[label + "_lo"] = lower[j, k]
            row[label + "_hi"] = upper[j, k]
            # A tie in the rank sum can differ at the final floating-point bit.
            row[METRICS[k] + "_wins"] = int((rounds[:, j, k] > 1e-12).sum())
        gains.append(row)
    return summary, gains


def write(filename, rows):
    with (TABLES / filename).open("x", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    y, ctrl, fold, additive, predictions = read_data()
    rows, values = evaluate(y, ctrl, fold, additive, predictions)
    summary, gains = summarize(values, fold)
    TABLES.mkdir(exist_ok=True)
    write("pair_folds.csv", rows)
    write("pair_summary.csv", summary)
    write("pair_gains.csv", gains)
    print(f"PASS {N} combinations, {NS} singles, {R} repeats, {len(rows)} fold/model rows, {REPS} draws")
    for row in gains:
        print(row["second"], *(f"{k}={row[k]:+.6f}" for k in EFFECTS))


if __name__ == "__main__":
    main()
