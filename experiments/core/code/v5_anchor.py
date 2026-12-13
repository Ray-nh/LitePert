"""Training-only composition anchor for combinations. No test outcomes read here."""

from core_paths import require_run
from v2_assets import write_record
from v4_eval import *


def anchored(kind, d, s, key):
    root, run = source_paths(kind, d, s)
    meta = js(root / "metadata.json")
    mp = meta["pert_gene_indices"]
    tr = dict(np.load(run / "train_targets.npz"))
    y = tr["condition_means"].astype("float64")
    counts = tr["condition_counts"]
    empirical = collections.defaultdict(list)
    for j, c in enumerate(tr["condition_names"]):
        if len(mp[c]) == 1:
            empirical[mp[c][0]].append(j)
    observed = {g: np.average(y[ids], axis=0, weights=counts[ids]) for g, ids in empirical.items()}
    combos = [
        (i, mp[c])
        for i, c in enumerate(tr["condition_names"])
        if len(mp[c]) == 2 and all(k in observed for k in mp[c])
    ]
    assert len(combos) >= 20
    x = np.stack([observed[a] + observed[b] for i, (a, b) in combos])
    t = np.stack([y[i] for i, ab in combos])
    xc = x - x.mean(0)
    tc = t - t.mean(0)
    w = float((xc * tc).sum() / ((xc * xc).sum() + 0.01))
    intercept = t.mean(0) - w * x.mean(0)
    neural = dict(np.load(P / f"singles_{key}.npz"))
    estimates = {}
    for c, v in zip(neural["conditions"], neural["pred"]):
        if mp[c][0] not in observed:
            estimates[c] = v
    # Queries require only their target labels, never their response columns.
    temp = {}
    for split in ["val", "test"]:
        for pref, model in [("", "stack"), ("rank_", "rank")]:
            tab = dict(np.load(P / f"{pref}{key}_{split}.npz"))
            for c, value in zip(tab["conditions"], tab[model]):
                if len(mp[c]) == 1:
                    temp.setdefault(c, {})[model] = value
    blended = collections.defaultdict(list)
    for c, v in estimates.items():
        blended[mp[c][0]].append(0.5 * v + 0.25 * temp[c]["stack"] + 0.25 * temp[c]["rank"])
    unseen = {i: np.mean(a, axis=0) for i, a in blended.items()}
    assert not set(observed) & set(unseen)
    anchor = {**observed, **unseen}
    assert len(anchor) == 102

    def predict(names):
        proxy = []
        hit = []
        for c in names:
            ids = mp[c]
            hit.append(sum(i in observed for i in ids))
            if len(ids) == 1:
                assert ids[0] in unseen
                proxy.append(anchor[ids[0]])
            else:
                assert len(ids) == 2
                proxy.append(intercept + w * (anchor[ids[0]] + anchor[ids[1]]))
        return np.stack(proxy), np.array(hit)

    report = dict(
        n_pairs=len(combos),
        n_known=len(observed),
        n_unseen=len(unseen),
        slope=w,
        train_residual_ratio=float(np.sum((tc - w * xc) ** 2) / np.sum(tc**2)),
        single_input=sha(P / f"singles_{key}.npz"),
    )
    return predict, report


def apply_anchor(p, names, predict):
    base = 0.5 * p["litepert"] + 0.25 * p["stack"] + 0.25 * p["rank"]
    anchor, num = predict(names)
    n = np.array([len(set(c.split("+")) - {"ctrl"}) for c in names])
    combined = n > 1
    result = {"litepert": p["litepert"], "hybrid50": p["hybrid50"], "no_anchor": base, "anchor": anchor}
    for weight in [0.35, 0.65, 1.0]:
        result["fixed" + str(round(100 * weight))] = np.where(
            combined[:, None], base + weight * (anchor - base), base
        )
    w = np.where(combined, np.where(num > 0, 0.70, 0.3), 0.0)[:, None]
    result["adaptive"] = base + w * (anchor - base)
    result["neural_anchor"] = np.where(
        combined[:, None], p["litepert"] + w * (anchor - p["litepert"]), p["litepert"]
    )
    return result, num


def run():
    rows = []
    meta = {}
    for kind, d, s, k in jobs():
        if d != "norman":
            continue
        pred, meta[k] = anchored(kind, d, s, k)
        b, p, root, u = get(kind, d, s, k, "val")
        candidates, hits = apply_anchor(p, b["conditions"].tolist(), pred)
        for name, m in candidates.items():
            a = fast(m, b["truth"].astype("float64"), b["control_mean"].astype("float64"))
            rows.append(dict(kind=kind, dataset=d, seed=s, model=name, **a))
    write_csv(T / "v5_validation.csv", rows)
    write_record(T / "anchors.json", meta)
    summary(rows)


if __name__ == "__main__":
    require_run()
    run()
