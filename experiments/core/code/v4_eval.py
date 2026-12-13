from core_paths import require_run
from v3_eval import *
from v4_train import sources


def get(kind, d, s, key, mode):
    b, p, r, u = extended(kind, d, s, key, mode)
    rank = js(T / f"rank_{key}.json")
    assert rank["sources"] == sources() and rank["profile"] == sha(T / f"augmented_{key}.json")
    fn = f"rank_{key}_{mode}.npz"
    assert sha(P / fn) == rank["pred_files"][fn]
    a = dict(np.load(P / fn))
    p["rank"] = a["rank"][align(b["conditions"].tolist(), a)]
    return b, p, r, u


def run():
    rows = []
    for kind, d, s, key in jobs():
        b, p, r, u = get(kind, d, s, key, "val")
        y = b["truth"].astype("float64")
        c = b["control_mean"].astype("float64")
        multi = any(len(z) > 1 for z in js(r / "metadata.json")["pert_gene_indices"].values())
        for name, x in {
            "rank": p["rank"],
            "rank50": 0.5 * (p["rank"] + p["litepert"]),
            "rank80": 0.8 * p["rank"] + 0.2 * p["litepert"],
            "rank40stack": 0.4 * p["rank"] + 0.6 * p["stack"],
            "rank30": 0.3 * p["rank"] + 0.7 * p["litepert"],
            "rank_def": 0.5 * (p["rank"] + p["stack" if multi else "aug_stack"]),
            "rank_struct": (
                (0.25 * p["rank"] + 0.25 * p["stack"] + 0.5 * p["litepert"])
                if multi
                else 0.5 * (p["rank"] + p["aug_stack"])
            ),
        }.items():
            rows.append(dict(kind=kind, dataset=d, seed=s, model=name, **fast(x, y, c)))
    write_csv(T / "v4_validation.csv", rows)
    summary(rows)


if __name__ == "__main__":
    require_run()
    run()
