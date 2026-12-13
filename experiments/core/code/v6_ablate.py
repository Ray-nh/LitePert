"""Refit the train-only stack and rank calibrator after removing each family. Backbone held fixed."""

from core_paths import require_run, new_output
from v2_assets import save_arrays, write_record
from core_runtime import DEVICE, device_label
import os, sys, hashlib
import torch, numpy as np
from v2_assets import js, sha, T, P, O
from v3_model import Data, bank, pred_family, self_adjust, ten
from v2_train import jobs, utc
from v4_train import train, sources
from scipy.optimize import nnls

# These masking rules exclude every component using a removed view.
DROP = {
    "without_GO": {
        "go",
        "facts",
        "local_go",
        "consensus",
        "compound",
        "joint",
        "go2",
        "cross",
        "local_structure",
    },
    "without_response": {"response", "absresponse", "joint", "cross"},
    "without_text": {
        "genept",
        "function",
        "facts",
        "poly",
        "neighbors",
        "consensus",
        "shared",
        "compound",
        "joint",
        "local_func",
    },
    "without_control": {"profile", "abundance", "cross"},
}


def code():
    return {**sources(), "v6_ablate.py": sha(O / "code/v6_ablate.py")}


def study(data):
    rows = []
    names = None
    for fit, q in data.folds():
        avg, ex = pred_family(data, fit, q)
        names = sorted(ex)
        m = torch.as_tensor(data.mask[q], device=DEVICE)
        ref = torch.where(m, ten(self_adjust(data, fit, q)), avg[None, :])
        X = torch.stack([ex[k].masked_fill(m, 0.0) for k in names], dim=-1)
        rows.append((ref, X, data.y[q], m))
    span = np.arange(data.n, len(data.all))
    fit = np.arange(data.n)
    avg, ex = pred_family(data, fit, span)
    direct = self_adjust(data, fit, span)
    out = {}
    wts = {}
    for name, exclude in DROP.items():
        keep = [k for k in names if k not in exclude]
        idx = [names.index(k) for k in keep]
        part = [(a, X[:, :, idx], y) for a, X, y, m in rows]
        G = 0
        H = 0
        for a, X, y in part:
            mat = X.flatten(0, 1)
            G = G + mat.T @ mat
            H = H + mat.T @ (y - a).flatten()
        G = G.cpu().numpy()
        H = H.cpu().numpy()
        prior = np.array([{"genept": 0.4, "function": 0.2, "consensus": 0.4}.get(k, 0.0) for k in keep])
        lam = 0.035 * max(np.trace(G) / len(keep), 1e-9)
        J = np.linalg.cholesky(G + lam * np.eye(len(keep)))
        coef = nnls(J.T, np.linalg.solve(J, H + lam * prior))[0]
        coef /= max(1.0, coef.sum() / 1.6)
        model = {"weights": dict(zip(keep, coef.tolist()))}
        fitted = train(data, part, keep, model)
        wts[name] = {
            "initial": model["weights"],
            "adjusted": fitted["weights"],
            "objective": fitted["history"],
        }
        for typ, weights in [("rank", fitted["weights"]), ("stack", model["weights"])]:
            p = avg + sum(ex[k] * weights[k] for k in keep)
            out[name + "_" + typ] = np.where(data.mask[span], direct, p.cpu().numpy())
    return out, wts


def main():
    torch.set_num_threads(4)
    assets = bank()
    for kind, d, s, key in jobs():
        rec = T / f"drop_{key}.json"
        new_output(rec)
        data = Data(kind, d, s, assets)
        out, weights = study(data)
        assert all(np.isfinite(v).all() for v in out.values())
        file = P / f"drop_{key}.npz"
        save_arrays(file, conditions=data.all[data.n :], **out)
        write_record(
            rec,
            {
                "sha": sha(file),
                "sources": code(),
                "weights": weights,
                "utc": utc(),
                "signature": data.signature,
            },
        )
        print(utc(), key, flush=True)
    print("ABLATIONS_REFIT_DONE")


if __name__ == "__main__":
    require_run()
    main()
