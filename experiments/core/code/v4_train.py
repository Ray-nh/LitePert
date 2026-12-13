"""Condition-level scoring calibration from blocked OOF predictions, fit entirely in training."""

from core_paths import require_run, new_output
from v2_assets import save_arrays, write_record
from core_runtime import DEVICE, device_label
import time, datetime, sys, os
from v3_model import *
from v2_assets import O
from v2_train import jobs, utc
from v3_train import hashes as prev_hashes
import torch.nn.functional as F


def sources():
    return {**prev_hashes(), "v4_train.py": sha(O / "code/v4_train.py")}


def compose(data, model):
    # No held target of a validation-like row contributes to its OOF model.
    reference = model["weights"]
    order = list(sorted(reference))
    fold_rows = []
    for fit, q in data.folds():
        avg, experts = pred_family(data, fit, q)
        assert set(order) == set(experts)
        querymask = torch.as_tensor(data.mask[q], device=DEVICE)
        anchors = avg[None, :].expand(len(q), -1)
        anchors = torch.where(querymask, ten(self_adjust(data, fit, q)), anchors)
        columns = torch.stack([experts[name].masked_fill(querymask, 0.0) for name in order], dim=-1)
        fold_rows.append((anchors, columns, data.y[q]))
    return fold_rows, order


def train(data, rows, order, model):
    ctl = ten(data.ctl)
    anchor = ten([model["weights"][k] for k in order])
    # Global coefficients with a smooth pairwise L1 ranking penalty.
    theta = anchor.detach().clone().requires_grad_()
    optimizer = torch.optim.Adam([theta], lr=0.021)
    total = sum(len(t[0]) for t in rows)
    seed = 20190 + data.seed
    rng = np.random.default_rng(seed)
    samples = []
    for a, column, target in rows:
        m = len(a)
        assert m > 1
        scale = torch.abs(target - a).mean().detach().clamp_min(1.0e-6)
        noise = (target - a).square().mean().detach().clamp_min(1.0e-8)
        idx = torch.arange(m, device=DEVICE)
        # These negatives and the positive truths are from the same training fold.
        k = min(10, m - 1)
        similar = (
            torch.cdist(target, target, p=1)
            .fill_diagonal_(float("inf"))
            .topk(k, dim=1, largest=False)
            .indices
        )
        samples.append((a, column, target, scale, noise, idx, similar))
    history = []
    for step in range(121):
        optimizer.zero_grad(set_to_none=True)
        objective = 0.0
        ranking = 0.0
        residual = 0.0
        correlation = 0.0
        for a, X, y, scale, noise, idx, near in samples:
            n = len(a)
            pred = a + X @ theta
            err = pred - y
            mse = err.square().mean() / noise
            delta = pred - ctl
            gold = y - ctl
            cs = F.cosine_similarity(
                delta - delta.mean(1, keepdim=True), gold - gold.mean(1, keepdim=True), dim=1
            ).mean()
            wrong = (idx[:, None] + torch.as_tensor(rng.integers(1, n, size=(n, 10)), device=DEVICE)) % n
            neighbors = torch.cat([wrong, near], dim=1)
            d_good = err.abs().mean(1, keepdim=True)
            d_alt = (pred[:, None, :] - y[neighbors]).abs().mean(2)
            # τ is relative to this fold's mean absolute error of the condition-free reference.
            rank = (torch.sigmoid((d_good - d_alt) / (0.085 * scale))).mean()
            frac = n / total
            ranking = ranking + frac * rank
            residual = residual + frac * mse
            correlation = correlation + frac * cs
            objective = objective + frac * (mse + 0.55 * (1 - cs) + 0.6 * rank)
        objective = objective + 0.035 * (theta - anchor).square().sum()
        if step % 20 == 0:
            history.append(
                [step, *torch.stack([objective, residual, correlation, ranking]).detach().cpu().tolist()]
            )
        if step == 120:
            break
        objective.backward()
        optimizer.step()
        with torch.no_grad():
            theta.clamp_(min=0.0)
            theta.mul_(torch.clamp(2.0 / theta.sum().clamp_min(1.0e-8), max=1.0))
    assert torch.isfinite(theta).all()
    return dict(weights=dict(zip(order, theta.detach().cpu().tolist())), history=history)


def main():
    torch.set_num_threads(4)
    torch.manual_seed(42)
    costs = bank()
    code = sources()
    print(utc(), "start", device_label())
    for kind, d, s, key in jobs():
        out = T / ("rank_" + key + ".json")
        new_output(out)
        t = time.perf_counter()
        data = Data(kind, d, s, costs)
        original = js(T / f"augmented_{key}.json")
        assert original["sources"] == prev_hashes() and original["signature"] == data.signature
        rows, order = compose(data, original["model"])
        fitted = train(data, rows, order, original["model"])
        pred = forward(data, fitted, np.arange(data.n, len(data.all)))["stack"]
        files = {}
        for mode, sl in [("val", slice(0, len(data.val))), ("test", slice(len(data.val), None))]:
            name = f"rank_{key}_{mode}.npz"
            save_arrays(P / name, conditions=data.all[data.n :][sl], rank=pred[sl])
            files[name] = sha(P / name)
        write_record(
            out,
            dict(
                sources=code,
                profile=sha(T / f"augmented_{key}.json"),
                fit=fitted,
                pred_files=files,
                time_s=time.perf_counter() - t,
                utc=utc(),
            ),
        )
        print(
            key,
            round(time.perf_counter() - t, 2),
            round(fitted["history"][0][1], 4),
            round(fitted["history"][-1][1], 4),
            flush=True,
        )
    print(utc(), "RANK_DONE")


if __name__ == "__main__":
    require_run()
    main()
