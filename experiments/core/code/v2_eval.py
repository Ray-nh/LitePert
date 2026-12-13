from core_paths import require_run
from v2_train import *
import csv, collections, statistics
from scjev.metrics import evaluate_pseudobulk, pearson_rows, discrimination_scores

METRICS = ["mse", "delta_pearson", "pds", "de20_mse", "de20_delta_pearson"]


def write_csv(path, rows):
    with path.open("x", encoding="utf8", newline="") as fp:
        w = csv.DictWriter(fp, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def source_paths(kind, d, s):
    flag = kind == "module"
    root = B / "data" / ("mechanism_v1" if flag else "") / "processed" / d / f"seed{s}"
    run = (
        B
        / "results"
        / ("mechanism_v1" if flag else "functional_prior_v1")
        / d
        / ("functional_reference" if flag else "functional_true")
        / f"seed{s}"
    )
    return root, run


def inputs(kind, d, s, key, mode):
    assert mode in ("val", "test")
    root, run = source_paths(kind, d, s)
    rec = js(T / f"model_{key}.json")
    assert rec["sources"] == hashes()
    fn = f"{key}_{mode}.npz"
    assert sha(P / fn) == rec["pred_files"][fn]
    preds = dict(np.load(P / fn))
    filename = "validation" if mode == "val" else "test"
    rec0 = js(run / ("train_complete.json" if mode == "val" else "complete.json"))
    assert (
        sha(run / (filename + "_predictions.npz"))
        == rec0["artifact_sha256"][filename + "_predictions.npz"]
    )
    base = dict(np.load(run / (filename + "_predictions.npz")))
    names = base["conditions"].tolist()
    assert set(names) == set(js(root / "split.json")[mode])
    idx = align(names, preds)
    fc = {k: arr[idx] for k, arr in preds.items() if k != "conditions"}
    fc["litepert"] = base["predictions"].astype("float64")
    fc["hybrid50"] = 0.5 * (fc["litepert"] + fc["genept"])
    return base, fc, root, run


def fast(p, y, c):
    return dict(
        mse=float(((p - y) ** 2).mean()),
        delta_pearson=float(np.nanmean(pearson_rows(p - c, y - c))),
        pds=float(discrimination_scores(p - c, y - c).mean()),
    )


def variants(fc):
    ans = {k: v for k, v in fc.items() if k not in ("shared", "compound")}
    for branch in ["stack", "expanded", "consensus"]:
        for w in [0.5, 0.75]:
            ans[branch + str(round(w * 100))] = (1 - w) * fc["litepert"] + w * fc[branch]
    if "shared" in fc:
        ans["shared"] = fc["shared"]
        ans["compound"] = fc["compound"]
    return ans


def run():
    rows = []
    for kind, d, s, key in jobs():
        b, p, root, run = inputs(kind, d, s, key, "val")
        for model, pred in variants(p).items():
            r = fast(pred, b["truth"].astype("float64"), b["control_mean"].astype("float64"))
            rows.append(dict(kind=kind, dataset=d, seed=s, model=model, **r))
    write_csv(T / "v2_validation.csv", rows)
    for kind in ("standard", "module"):
        for d in SETS:
            sub = [r for r in rows if r["kind"] == kind and r["dataset"] == d]
            print(kind, d)
            for name in [
                "litepert",
                "hybrid50",
                "genept",
                "stack",
                "expanded",
                "stack50",
                "stack75",
                "expanded75",
                "consensus",
                "shared",
                "compound",
            ]:
                rr = [r for r in sub if name == r["model"]]
                if rr:
                    print(name, *[round(statistics.mean(z[k] for z in rr), 5) for k in METRICS[:3]])
            a = js(T / f"model_{kind}_{d}_1.json")["model"]["weights"]
            print("coef1", [(k, round(w, 2)) for k, w in a.items() if w > 0.015])


if __name__ == "__main__":
    require_run()
    run()
