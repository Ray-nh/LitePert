"""Fit and cache all component forecasts. Only uses train targets and nonoutcome test features."""

from core_paths import require_run, new_output
from v2_assets import save_arrays, write_record
from core_runtime import DEVICE, device_label
from v2_assets import *
from v3_model import Data, bank, fit_stack, forward, torch
import datetime, time, sys
from scipy.spatial.distance import cdist

SETS = ["adamson", "norman", "replogle_rpe1_essential"]


def jobs():
    for kind in ("standard", "module"):
        for d in SETS:
            for s in (1, 2, 3):
                yield kind, d, s, f"{kind}_{d}_{s}"


def hashes():
    return {
        n: sha(O / "code" / n) for n in ["v2_assets.py", "v3_model.py", "v3_train.py", "v2_profiles.py"]
    }


def utc():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def align(names, arr):
    labels = arr["conditions"].tolist()
    assert len(labels) == len(set(labels)) and set(labels) == set(names)
    return np.array([labels.index(n) for n in names])


def run():
    torch.set_num_threads(4)
    assets = bank()
    stamp = hashes()
    print("train launched", utc(), device_label(), flush=True)
    for kind, d, s, key in jobs():
        rec = T / f"augmented_{key}.json"
        new_output(rec)
        start = time.perf_counter()
        data = Data(kind, d, s, assets)
        t = time.perf_counter()
        model = fit_stack(data)
        cv = time.perf_counter() - t
        ids = np.arange(data.n, len(data.all))
        pred = forward(data, model, ids)
        files = {}
        for split, sl in [("val", slice(0, len(data.val))), ("test", slice(len(data.val), None))]:
            fn = "aug_" + key + "_" + split + ".npz"
            save = {
                k: v[sl]
                for k, v in pred.items()
                if k in ("stack", "expanded", "response", "joint", "no_go")
            }
            save_arrays(P / fn, conditions=np.array([data.all[i] for i in ids[sl]]), **save)
            files[fn] = sha(P / fn)
        info = dict(
            dataset=d,
            seed=s,
            kind=kind,
            input_sha=data.hashes,
            signature=data.signature,
            pred_files=files,
            model=model,
            sources=stamp,
            n_train=data.n,
            n_val=len(data.val),
            n_test=len(data.test),
            created=utc(),
            oof_seconds=cv,
            total_seconds=time.perf_counter() - start,
        )
        write_record(rec, info)
        print(
            key,
            "OOF vs original kernel",
            round(model["relative_oof_residual"] / model["base_oof_residual"], 4),
            "fit",
            round(cv, 2),
            flush=True,
        )
    print("FIT_DONE", utc())


if __name__ == "__main__":
    require_run()
    run()
