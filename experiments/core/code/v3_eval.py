from core_paths import require_run
from v2_eval import *
from v3_train import hashes as hashes3


def extended(kind, d, s, key, mode):
    b, p, r, u = inputs(kind, d, s, key, mode)
    rec = js(T / f"augmented_{key}.json")
    assert rec["sources"] == hashes3()
    fn = f"aug_{key}_{mode}.npz"
    assert sha(P / fn) == rec["pred_files"][fn]
    ae = dict(np.load(P / fn))
    idx = align(b["conditions"].tolist(), ae)
    for k in ae:
        if k != "conditions":
            p["aug_" + k] = ae[k][idx]
    return b, p, r, u


def combine(fc):
    ans = {
        k: fc[k]
        for k in [
            "litepert",
            "hybrid50",
            "genept",
            "stack",
            "aug_stack",
            "aug_response",
            "aug_joint",
            "aug_no_go",
        ]
    }
    for k in ("stack", "aug_stack"):
        for w in (0.5, 0.75):
            ans[k + str(int(w * 100))] = w * fc[k] + (1 - w) * fc["litepert"]
    return ans


def summary(rows):
    for kind in ("standard", "module"):
        print(kind)
        for d in SETS:
            rr = [r for r in rows if r["kind"] == kind and r["dataset"] == d]
            print(d, "MSE, ΔPearson, PDS")
            for name in dict.fromkeys(r["model"] for r in rr):
                m = [z for z in rr if z["model"] == name]
                print(name, *[round(statistics.mean(z[k] for z in m), 5) for k in METRICS[:3]])


def run():
    rows = []
    for kind, d, s, key in jobs():
        b, p, root, run = extended(kind, d, s, key, "val")
        for name, pred in combine(p).items():
            a = fast(pred, b["truth"].astype("float64"), b["control_mean"].astype("float64"))
            rows.append(dict(kind=kind, dataset=d, seed=s, model=name, **a))
    write_csv(T / "v3_validation.csv", rows)
    summary(rows)


if __name__ == "__main__":
    require_run()
    run()
