"""Freeze one rule before comparative assessment; evaluate both protocols identically."""

from core_paths import require_run, RUN
from v2_assets import save_arrays, write_record
from core_runtime import DEVICE, device_label
from v5_anchor import *
import v6_ablate as ab
import v4_train as rk
import v3_train as aug
import v2_train as core
import sys, os, scipy, datetime
from scjev.metrics import evaluate_pseudobulk, discrimination_scores

TEST_LOCK = T / "mv_freeze.json"
GROUP = [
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
]


def fingerprints():
    rel = sorted((O / "code").glob("v*.py"))
    ref = {p.name: sha(p) for p in rel}
    ref["source_metrics"] = sha(O / "code/scjev/metrics.py")
    meta = {
        f.name: sha(f)
        for f in sorted(T.glob("*.json"))
        if f.name.startswith(
            (
                "model_",
                "augmented_",
                "rank_",
                "drop_",
                "anchors",
                "feature_assets",
                "v2_training_profiles",
            )
        )
    }
    assert len(meta) == 75, len(meta)
    val = {p.name: sha(p) for p in T.glob("v*_validation.csv")}
    return {"source": ref, "fit_meta": meta, "validation": val}


def metrics(p, truth, ctl, names, de):
    m = evaluate_pseudobulk(p, truth, ctl, names, de)
    stats = {k: m["metrics"][k] for k in METRICS}
    assert np.isfinite(list(stats.values())).all()
    return stats, m["per_condition"]


def compose_predictions(kind, d, s, key, mode):
    b, p, root, run = get(kind, d, s, key, mode)
    y = b["truth"].astype("float64")
    ctl = b["control_mean"].astype("float64")
    names = b["conditions"].tolist()
    descriptor = js(T / f"model_{key}.json")
    assert sha(root / "de_indices.json") == descriptor["input_sha"]["de_indices.json"]
    assert sha(root / "metadata.json") == descriptor["input_sha"]["metadata.json"]
    assert sha(run / "train_targets.npz") == descriptor["input_sha"]["train_targets.npz"]
    meta = js(root / "metadata.json")
    de = js(root / "de_indices.json")
    drop = js(T / f"drop_{key}.json")
    assert drop["sources"] == ab.code() and drop["signature"] == descriptor["signature"]
    drp = P / f"drop_{key}.npz"
    assert sha(drp) == drop["sha"]
    blobs = dict(np.load(drp))
    idx = [blobs["conditions"].tolist().index(n) for n in names]
    nt = np.array([len(meta["pert_gene_indices"][c]) for c in names])
    split = js(root / "split.json")
    multi = any(len(meta["pert_gene_indices"][c]) == 2 for c in split["train"])
    models = {k: p[k] for k in ("litepert", "hybrid50", "rank", "stack")}
    models.update(context_stack=p["aug_stack"], single_view=p["genept"])
    for fam in ab.DROP:
        models[fam] = blobs[fam + "_rank"][idx]
    if multi:
        assert d == "norman"
        model, report = anchored(kind, d, s, key)
        assert report == js(T / "anchors.json")[key]
        candidates, hits = apply_anchor(p, names, model)
        models["mv"] = candidates["fixed65"]
        models["base_mix"] = candidates["no_anchor"]
        # Removing only the rank penalty from the global term. Keep component estimates fixed.
        no_rank = 0.5 * p["litepert"] + 0.25 * p["stack"] + 0.25 * p["aug_stack"]
        models["no_rank"] = np.where(
            (nt == 2)[:, None], 0.35 * no_rank + 0.65 * candidates["anchor"], no_rank
        )
    else:
        assert (nt == 1).all()
        hits = np.zeros(len(names), int)
        models["mv"] = 0.1 * p["litepert"] + 0.45 * (p["rank"] + p["aug_stack"])
        models["base_mix"] = models["mv"]
        models["no_rank"] = 0.1 * p["litepert"] + 0.90 * p["aug_stack"]
    assert set(models) == set(GROUP) and all(z.shape == y.shape for z in models.values())
    return models, names, y, ctl, meta, de, hits, nt, run


def score(mode, outname):
    rows = []
    detail = []
    audit = []
    predhash = {}
    for kind, d, s, key in jobs():
        models, names, y, ctl, meta, de, hits, nt, run = compose_predictions(kind, d, s, key, mode)
        base = {"kind": kind, "dataset": d, "seed": s}
        n = len(names)
        truth_rms = np.sqrt(np.mean((y - ctl) ** 2, axis=1))
        strata = np.empty(n, dtype="<U6")
        for label, ii in zip(
            ["weak", "medium", "strong"], np.array_split(np.argsort(truth_rms, kind="stable"), 3)
        ):
            strata[ii] = label
        old = js(run / (("test" if mode == "test" else "validation") + "_metrics.json"))["metrics"]
        for arm in GROUP:
            v, z = metrics(models[arm], y, ctl, names, de)
            if arm == "litepert":
                assert all(abs(v[k] - old[k]) < 1e-7 for k in METRICS)
            rows.append({**base, "model": arm, "n": n, **v})
            if mode == "test" and arm in ("litepert", "hybrid50", "mv", "base_mix", "rank", "no_rank"):
                for i, c in enumerate(names):
                    detail.append(
                        {
                            **base,
                            "model": arm,
                            "condition": c,
                            "size": int(nt[i]),
                            "seen": int(hits[i]),
                            "intensity": strata[i],
                            "amplitude": truth_rms[i],
                            **{k: z[c][k] for k in METRICS},
                        }
                    )
        if mode == "test":
            dest = RUN / "evidence" / kind
            dest.mkdir(parents=True, exist_ok=True)
            path = dest / f"{d}_{s}.npz"
            data = dict(conditions=names, **models)
            # Store both splits with the truth, control and evaluation panel.
            data.update(
                truth=y,
                control_mean=ctl,
                output_genes=meta["output_genes"],
                de_idx=np.stack([de[c] for c in names]),
            )
            save_arrays(path, **data)
            predhash[path.relative_to(RUN).as_posix()] = sha(path)
            audit.append(
                {
                    **base,
                    "n": n,
                    "test_file": sha(run / "test_predictions.npz"),
                    "source": sha(run / "run.json"),
                    "pred": predhash[path.relative_to(RUN).as_posix()],
                }
            )
        print(mode, key, n, flush=True)
    assert len(rows) == len(GROUP) * 18
    write_csv(T / outname, rows)
    if mode == "test":
        write_csv(T / "mv_conditions.csv", detail)
        write_csv(T / "mv_sources.csv", audit)
    return predhash


def main(mode):
    torch.set_num_threads(4)
    if mode == "freeze":
        assert not TEST_LOCK.exists()
        score("val", "mv_validation.csv")
        conf = {
            "code": fingerprints(),
            "val_sha": sha(T / "mv_validation.csv"),
            "frozen_at": utc(),
            "primary": "mv",
            "primary_metric": "MSE, macro over conditions; equal weight over the three seeds within dataset",
            "model_design": "Developed against existing benchmark and validation summaries. All weights trained split-locally.",
            "single_only": "0.10 LitePert + 0.45 contextual nonnegative stack + 0.45 rank-adjusted stack.",
            "with_combinations": "0.50 LitePert + 0.25 stack + 0.25 rank; for doubles blend this with training-only pair regression at 0.35:0.65.",
            "comparators": GROUP,
            "secondary": "delta_pearson, PDS, de20_mse, de20_delta_pearson; evaluate all arms regardless of performance",
            "note": "Test sets are historical; any claim of prospectively independent validation excluded.",
        }
        write_record(TEST_LOCK, conf)
        print("LOCKED", sha(TEST_LOCK), flush=True)
    elif mode == "test":
        assert not (T / "mv_complete.json").exists()
        frozen = js(TEST_LOCK)
        assert frozen["code"] == fingerprints() and frozen["val_sha"] == sha(T / "mv_validation.csv")
        start = utc()
        predhash = score("test", "mv_test.csv")
        write_record(
            T / "mv_complete.json",
            dict(
                start=start,
                end=utc(),
                freeze=sha(TEST_LOCK),
                files=predhash,
                metrics=sha(T / "mv_test.csv"),
                detail=sha(T / "mv_conditions.csv"),
                np=np.__version__,
                scipy=scipy.__version__,
                torch=torch.__version__,
                device=device_label(),
                n_runs=len(predhash),
            ),
        )
        print("ASSESSMENT_DONE", flush=True)
    else:
        raise ValueError(mode)


if __name__ == "__main__":
    require_run()
    main(sys.argv[1])
