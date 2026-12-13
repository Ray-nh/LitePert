"""Check the reported estimates offline using the public tables and Python only."""
import csv
import math
from pathlib import Path
from statistics import mean

RESULTS = Path(__file__).resolve().parents[1] / "results"


def read(name):
    with (RESULTS / (name + ".csv")).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def select(rows, **keys):
    return [r for r in rows if all(r[k] == str(v) for k, v in keys.items())]


def one(rows, **keys):
    found = select(rows, **keys)
    if len(found) != 1:
        raise ValueError(f"Expected a unique record for {keys}, found {len(found)}")
    return found[0]


def check(value, expected, label):
    if not math.isclose(float(value), float(expected), rel_tol=1e-9, abs_tol=1e-11):
        raise ValueError(f"{label} mismatch: {value} vs {expected}")


def reduction(new, baseline):
    return 100 * (1 - float(new) / float(baseline))


def main_benchmark():
    metrics = read("mv_independent_metrics")
    summary = read("mv_independent_summary")
    check(len(metrics), 234, "benchmark row count")
    for kind in ["standard", "module"]:
        subset = select(metrics, kind=kind)
        keys = sorted(set(r["dataset"] for r in subset))
        check(len(keys), 3, "datasets")
        for dataset in keys + ["all"]:
            rows = subset if dataset == "all" else select(subset, dataset=dataset)
            mse = {}
            for model in ("mv", "litepert", "hybrid50"):
                scores = select(rows, model=model)
                check(len(scores), 9 if dataset == "all" else 3, "split count")
                check(len({(r["dataset"], r["seed"]) for r in scores}), len(scores), "distinct splits")
                mse[model] = mean(float(r["mse"]) for r in scores)
            for base in ("litepert", "hybrid50"):
                row = one(summary, kind=kind, dataset=dataset, first="mv", second=base,
                          metric="mse_reduction_pct")
                gain = reduction(mse["mv"], mse[base])
                check(gain, row["estimate"], f"{kind}/{dataset}/{base}")
                if dataset == "all":
                    print(f"{kind} vs {base}: {gain:.2f}% MSE reduction")


def transfer():
    subset = dict(task="matched", panel="full", budget="all")
    summary = select(read("reverse_summary"), **subset)
    effects = select(read("reverse_contrasts"), **subset)
    for dataset in ("k562", "rpe1"):
        rows = select(summary, dataset=dataset)
        for first, second in [("annotation", "none"), ("both", "reference"),
                              ("reference", "none"), ("both", "annotation")]:
            r = one(rows, arm=first)
            check(r["n_test"], 843, "shared targets")
            gain = reduction(r["mse"], one(rows, arm=second)["mse"])
            ref = one(effects, dataset=dataset, first=first, second=second)
            check(gain, ref["mse_reduction_pct"], f"{dataset}/{first}/{second}")
            print(f"{dataset} {first} vs {second}: {gain:.2f}% MSE reduction")


def pool(rows, count):
    n = sum(int(r[count]) for r in rows)
    return sum(float(r["mse"]) * int(r[count]) for r in rows) / n


def inference():
    groups = read("joint_folds")
    summary = read("joint_summary")
    check(len(groups), 40, "timing rows")
    check(len(summary), 8, "configurations")
    totals = {}
    for record in summary:
        arm = record["arm"]
        rows = select(groups, arm=arm)
        check(len(rows), 5, arm)
        check(len({r["fold"] for r in rows}), 5, arm)
        check(sum(int(r["n_test"]) for r in rows), 843, arm)
        check(pool(rows, "n_test"), record["mse"], arm)
        ms = sum(float(r["median_ms"]) for r in rows)
        check(ms, record["sum_fold_median_ms"], arm)
        totals[arm] = ms / 1000
    mse = {r["arm"]: r["mse"] for r in summary}
    print(f"joint8 vs joint300: {-reduction(mse['joint8'], mse['joint300']):.4f}% MSE increase")
    print(f"joint8 vs neural300: {reduction(mse['joint8'], mse['neural300']):.2f}% MSE reduction")
    print(f"joint300 {totals['joint300']:.3f}s, joint8 {totals['joint8']:.3f}s")
    print(f"neural300 time / joint8 time: {totals['neural300'] / totals['joint8']:.2f}x")


def generalization():
    cold, summary = read("cold_folds"), read("cold_summary")
    check(len(cold), 120, "target rows")
    for r in read("cold_gains"):
        key = dict(dataset=r["dataset"], budget=r["budget"])
        scores = {}
        for model in ["rank", "genept"]:
            groups = select(cold, **key, model=model)
            check(len(groups), 5, model)
            scores[model] = pool(groups, "n")
            check(scores[model], one(summary, **key, model=model)["mse"], model)
        gain = reduction(scores["rank"], scores["genept"])
        check(gain, r["mse_reduction_pct"], "target holdout")
        print(f"Target holdout {r['dataset']} {r['budget']}: {gain:.2f}% MSE reduction")
    pairs, summary = read("pair_folds"), read("pair_summary")
    check(len(pairs), 300, "combination rows")
    scores = {}
    for r in summary:
        model = r["model"]
        runs = []
        for rep in range(1, 11):
            groups = select(pairs, model=model, repeat=rep)
            check(len(groups), 5, "combination groups")
            check(sum(int(g["n"]) for g in groups), 128, "combinations")
            runs.append(pool(groups, "n"))
        scores[model] = mean(runs)
        check(scores[model], r["mse"], model)
    for r in read("pair_gains"):
        gain = reduction(scores[r["first"]], scores[r["second"]])
        check(gain, r["mse_reduction_pct"], "combination holdout")
        if r["second"] == "calibrated":
            print(f"Combination holdout vs calibrated: {gain:.2f}% MSE reduction")


def language():
    data = read("arena")
    check(len(data), 10, "model-task rows")
    for model in ["ds", "gpt"]:
        total = low = high = 0
        coverage = 0
        for task, full in dict(CTA=608, CG=608, CC=608, PP=138, SQA=254).items():
            r = one(data, model=model, task=task)
            n = int(r["n"])
            check(r["full"], full, task)
            check(n, 246 if task == "SQA" else full, task)
            raw = [int(r["run1_raw"]), int(r["run2_raw"])]
            if not all(0 <= count <= 5 * n for count in raw):
                raise ValueError(f"Score outside the 0-5 range for {task}")
            score = 10 * sum(raw) / n
            low += 10 * sum(raw) / full
            high += 10 * (sum(raw) + 10 * (full - n)) / full
            check(score, r["score"], task)
            total += score
            coverage += n
        check(coverage, 2208, model)
        print(f"SC-Arena {model}: {total:.2f}/500, {coverage}/2216 questions per run, "
              f"full-set bounds [{low:.2f}, {high:.2f}]")
    keys = dict(dataset="all", weighting="question", replicate=1, metric="macro_ba")
    rows = select(read("strict_pp_summary"), **keys, setting="supervised", order="fixed")
    result = one(read("strict_pp_contrasts"), **keys, first="full", second="mean")
    score = float(one(rows, model="full")["mean"])
    diff = score - float(one(rows, model="mean")["mean"])
    check(diff, result["diff"], "balanced accuracy")
    print(f"PP balanced accuracy: {100 * score:.2f}% ({100 * diff:+.2f} percentage points)")
    judges = select(read("judge_repeat"), subset="all")
    exact = sum(int(r["n_exact"]) for r in judges if r["model"] != "all")
    check(exact / 552, one(judges, model="all")["exact_rate"], "repeated judging")
    print(f"Repeated judge agreement: {exact}/552 = {100 * exact / 552:.2f}%")


if __name__ == "__main__":
    main_benchmark()
    transfer()
    inference()
    generalization()
    language()
    print("Aggregate result checks passed.")
