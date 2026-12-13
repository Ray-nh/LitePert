"""Independently score MV predictions for the two protocols with NumPy and SciPy.

python -B mv_independent.py
Bootstrap conditions with fixed predictions and PDS reference pools.
"""

import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
from paired_study import (
    DATASETS,
    SEEDS,
    METRICS,
    matrix,
    labels,
    require,
    score,
    cluster_samples,
    unordered,
    summary_rows,
    write_table,
)

from core_paths import RUN as ROOT

T = ROOT / "tables"
KINDS = ("standard", "module")
MODELS = (
    "litepert",
    "hybrid50",
    "mv",
    "base_mix",
    "single_view",
    "stack",
    "context_stack",
    "rank",
    "no_rank",
    "without_GO",
    "without_text",
    "without_response",
    "without_control",
)
DETAIL = ("litepert", "hybrid50", "mv", "base_mix", "rank", "no_rank")
TOL = 1e-7
GROUPS = [(kind, d, s) for kind in KINDS for d in DATASETS for s in SEEDS]


def verify_manifest():
    manifest = json.loads((T / "mv_complete.json").read_text(encoding="utf-8-sig"))
    paths = {f"evidence/{kind}/{d}_{s}.npz" for kind, d, s in GROUPS}
    require(
        manifest["n_runs"] == len(GROUPS) and set(manifest["files"]) == paths,
        "mv_complete.json does not match the expected 18 groups",
    )
    targets = {
        **manifest["files"],
        "tables/mv_test.csv": manifest["metrics"],
        "tables/mv_conditions.csv": manifest["detail"],
        "tables/mv_freeze.json": manifest["freeze"],
    }
    for rel, expected in targets.items():
        digest = hashlib.sha256()
        with (ROOT / rel).open("rb") as f:
            for block in iter(lambda: f.read(1024 * 1024), b""):
                digest.update(block)
        require(digest.hexdigest() == expected, f"SHA256 mismatch {rel}")
    return len(targets)


def read_table(filename, detail=False):
    result = {}
    with (T / filename).open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            key = (row["kind"], row["dataset"], int(row["seed"]), row["model"])
            if detail:
                key += (row["condition"],)
            require(key not in result, f"{filename} duplicate row {key}")
            values = np.array([row[k] for k in METRICS], dtype=np.float64)
            result[key] = (None if detail else int(row["n"]), values)
    return result


def read_targets(z, n, order):
    y = matrix(z, "truth", (n, 1000))[order]
    control = matrix(z, "control_mean", (1000,))
    de = z["de_idx"]
    require(z["output_genes"].shape == (1000,), "Unexpected output gene count")
    require(
        de.shape == (n, 20)
        and de.dtype.kind in "iu"
        and de.min() >= 0
        and de.max() < 1000
        and (np.diff(np.sort(de, axis=1), axis=1) > 0).all(),
        "Invalid DE20 indices",
    )
    return y, control, de[order]


def evaluate_group(group, table, details, rows, errors):
    kind, dataset, seed = group
    filename = f"{dataset}_{seed}.npz"
    with np.load(ROOT / "evidence" / kind / filename, allow_pickle=False) as z:
        names = labels(z)
        n = len(names)
        shape = n, 1000
        if kind == "standard" and "truth" not in z:
            with np.load(ROOT / "evidence" / filename, allow_pickle=False) as original:
                pos = {c: i for i, c in enumerate(labels(original))}
                require(pos.keys() == set(names), f"{group} condition set mismatch")
                order = np.array([pos[c] for c in names])
                y, ctrl, de = read_targets(original, n, order)
                for method in ("litepert", "hybrid50"):
                    diff = np.max(
                        np.abs(matrix(z, method, shape) - matrix(original, method, shape)[order])
                    )
                    require(
                        diff <= (0 if method == "litepert" else TOL),
                        f"{group} {method} reference mismatch",
                    )
                    errors[method] = max(diff, errors[method])
        else:
            y, ctrl, de = read_targets(z, n, np.arange(n))
        keep = {}
        for method in MODELS:
            key = (*group, method)
            expected_n, expected = table.pop(key)
            require(n == expected_n, f"{key} unexpected row count")
            values = score(matrix(z, method, shape), y, ctrl, de)
            observed = np.nanmean(values, axis=0)
            err = np.max(np.abs(observed - expected))
            require(err <= TOL, f"{key} condition macro-average error {err}")
            errors["metrics"] = max(errors["metrics"], err)
            rows.append(
                dict(
                    kind=kind,
                    dataset=dataset,
                    seed=seed,
                    model=method,
                    n=n,
                    **dict(zip(METRICS, observed)),
                    max_abs_error=err,
                )
            )
            if method in DETAIL:
                target = np.stack([details.pop((*key, name))[1] for name in names])
                require(
                    np.array_equal(np.isnan(values), np.isnan(target)),
                    f"{key} metric missingness mismatch",
                )
                diff = np.nanmax(np.abs(values - target))
                require(diff <= TOL, f"{key} per-condition error {diff}")
                errors["detail"] = max(errors["detail"], diff)
            if method in ("mv", "litepert", "hybrid50"):
                keep[method] = values
    return names, keep


def contrasts(kind, reference, scores, options):
    methods = ("mv", reference)
    studies = []
    for i, dataset in enumerate(DATASETS):
        splits = []
        for seed in SEEDS:
            names, by_model = scores[kind, dataset, seed]
            splits.append((names, np.stack([by_model[m] for m in methods], axis=1)))
        averages = np.stack([np.nanmean(x, axis=0) for _, x in splits])
        # Reuse draws within each dataset and protocol. Report protocols separately.
        stream = i + len(DATASETS) * KINDS.index(kind)
        raw = cluster_samples(splits, options.reps, [options.seed, stream, 0])
        canonical = {unordered(c) for names, _ in splits for c in names}
        merged = (
            raw
            if len(canonical) == raw[1]
            else cluster_samples(splits, options.reps, [options.seed, stream, 1], collapse=True)
        )
        study = dict(seeds=averages, raw=raw, merged=merged, n_rows=sum(len(n) for n, _ in splits))
        studies.append(study)
        for row in summary_rows(dataset, [study], methods, options):
            yield {"kind": kind, **row}
    for row in summary_rows("all", studies, methods, options):
        yield {"kind": kind, **row}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reps", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=20261212)
    options = parser.parse_args()
    require(options.reps >= 1000 and options.seed >= 0, "Use at least 1000 draws and a nonnegative seed")
    hashes = verify_manifest()
    table = read_table("mv_test.csv")
    details = read_table("mv_conditions.csv", detail=True)
    n_details = len(details)
    errors = dict(litepert=0.0, hybrid50=0.0, metrics=0.0, detail=0.0)
    rows = []
    scores = {g: evaluate_group(g, table, details, rows, errors) for g in GROUPS}
    require(not table and not details, "Unverified CSV rows remain")
    summary = [
        r
        for kind in KINDS
        for baseline in ("litepert", "hybrid50")
        for r in contrasts(kind, baseline, scores, options)
    ]
    require(len(summary) == 96 and len(rows) == 234, "Unexpected number of summary rows")
    write_table(T / "mv_independent_metrics.csv", rows)
    write_table(T / "mv_independent_summary.csv", summary)
    report = [
        f"PASS  {hashes} SHA256 digests match mv_complete.json for 18 prediction files and three supporting tables.",
        f"Recomputed {len(rows)*5} metrics across 18 groups and 13 methods. Maximum absolute error {errors['metrics']:.12g}。",
        f"Checked {n_details*5} values across {n_details} condition rows. Maximum absolute error {errors['detail']:.12g}。",
        f"Paired bootstrap with {options.reps} draws and seed {options.seed}. Resample each condition within its dataset and share multiplicities across seeds.",
        "Normalize each split separately. Average splits, then datasets, with equal weights. Keep the PDS pool fixed.",
        "ci_low/high give the 95% percentile interval. unordered_ci_low/high pool equivalent names such as A+ctrl and ctrl+A.",
        "Intervals reflect condition sampling only. They exclude retraining, split selection and multiplicity correction. Report protocols separately.",
        "Differences equal mv minus reference. MSE reduction (%) = 100 * (1 - mean mv MSE / mean reference MSE). improved_splits counts strict gains.",
        "",
    ]
    with (T / "mv_independent.txt").open("x", encoding="utf-8") as report_file:
        report_file.write("\n".join(report))
    print(
        f"PASS {hashes} hashes; {len(rows)*5} metrics; {n_details*5} condition values; {len(summary)} contrasts."
    )


if __name__ == "__main__":
    main()
