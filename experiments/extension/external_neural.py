"""Five independent K562 FunctionalPriorScJev fits. No test scoring.

Run python external_neural.py. A fold commits only after writing its
best weights, validation predictions, unscored test predictions and JSON record.
Re-running skips verified completed folds and restarts an interrupted fold.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import random
import time
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from layout import W as ROOT, ROOT as PROJECT, TMP as WORK, CORE_CODE

DATASET = WORK / "dataset.npz"
CHECKPOINT = PROJECT / "checkpoints/scgpt"
PRED = ROOT / "pred"
TABLES = ROOT / "tables"

from scjev.functional_prior_model import FunctionalPriorScJev
from scjev.metrics import pearson_rows
from scjev.refinement_data import iter_grouped_batches
from scjev.scgpt_adapter import pretrained_gene_embeddings


SEED = 42
PAIR_SEED = 42
POOL = 300
BATCH = 128
EPOCHS = 30
PATIENCE = 10
ARCH = dict(n_outputs=1000, d_model=128, n_heads=4, n_layers=2, dropout=0.1)
PROTOCOL = dict(
    model="FunctionalPriorScJev",
    architecture=ARCH,
    seed=SEED,
    optimizer="Adam",
    lr=0.001,
    step_lr_gamma=0.9,
    clip_grad_norm=1.0,
    epochs=EPOCHS,
    patience=PATIENCE,
    objective="cell_mse",
    selection="maximum validation delta_pearson",
    precision="AMP float16",
    batch_limit=BATCH,
    group_size=8,
    groups_per_batch=16,
    inference_batch=BATCH,
    inference="FP32 with TF32, FP64 pooling and export, no test scoring",
    control_pool_size=POOL,
    control_pool_seed=SEED + 20000,
    pairing_seed=PAIR_SEED,
    sampling="Each training perturbation and every self-paired control once per epoch, "
    "with the original 8-by-16 grouped sampler. Random pairing fixed at epoch zero.",
    adaptations="K562 cell_y row indices replace original prepared cell IDs. Controls are "
    "appended after perturbations with a new control condition ID. "
    "Inference packs successive conditions into batches of at most 128.",
)


def require(ok, message):
    if not ok:
        raise ValueError(message)


def utc():
    return datetime.now(timezone.utc).isoformat()


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def array_sha(a):
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def identity():
    source = CORE_CODE / "scjev"
    modules = (
        "functional_prior_model",
        "scjev_model",
        "scgpt_adapter",
        "gene_symbols",
        "refinement_data",
        "metrics",
    )
    # Include only checkpoint names and content digests, never host paths.
    assets = {p.name: digest(p) for p in sorted(CHECKPOINT.iterdir()) if p.is_file()}
    require(assets, "Empty embedding checkpoint directory")
    return dict(
        dataset_sha256=digest(DATASET),
        script_sha256=digest(Path(__file__)),
        source_sha256={m: digest(source / f"{m}.py") for m in modules},
        scgpt_sha256=assets,
    )


def paths(f):
    return WORK / f"neural_{f}.pt", PRED / f"neural_{f}.npz", TABLES / f"neural_{f}.json"


def completed(f, hashes):
    weights, output, record = paths(f)
    if not record.exists():
        return False
    saved = json.loads(record.read_text(encoding="utf-8"))
    require(
        saved["fold"] == f
        and saved["complete"]
        and saved["protocol"] == PROTOCOL
        and all(saved[k] == v for k, v in hashes.items()),
        f"Fold {f} identity changed",
    )
    require(
        digest(output) == saved["pred_sha256"] and digest(weights) == saved["weights_sha256"],
        f"Fold {f} artifact changed",
    )
    print(f"fold={f} verified complete, skipping", flush=True)
    return True


def publish(path, writer):
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    with tmp.open("wb") as stream:
        writer(stream)
    tmp.replace(path)


def load():
    with np.load(DATASET, allow_pickle=False) as z:
        genes, targets, inputs = (
            z[k].astype(str).tolist() for k in ("genes", "targets", "input_genes")
        )
        raw_labels, folds = z["cell_label"], z["fold"]
        require(raw_labels.ndim == 1 and raw_labels.dtype.kind in "iu", "invalid cell labels")
        labels = raw_labels.astype(np.int64)
        y, ctrl, genept = z["cell_y"], z["xctrl"], z["genept"]
        truth, baseline = z["truth"], z["control_mean"]
    require(
        len(genes) == len(set(genes)) == 1000 and len(targets) == len(set(targets)) == 843,
        "unexpected panel or target universe",
    )
    require(
        inputs[:1000] == genes
        and len(inputs) == len(set(inputs))
        and set(inputs) == set(genes) | set(targets),
        "input gene registry mismatch",
    )
    require(
        folds.shape == (5, len(targets))
        and np.isin(folds, [0, 1, 2]).all()
        and all(set(s) == {0, 1, 2} for s in folds)
        and np.all((folds == 2).sum(0) == 1),
        "invalid fivefold coverage",
    )
    require(np.array_equal(np.unique(labels), np.arange(len(targets))), "incomplete cell labels")
    require(
        y.shape == (len(labels), 1000)
        and ctrl.shape == (len(ctrl), len(inputs))
        and len(ctrl)
        and genept.shape == (len(inputs), 1536)
        and truth.shape == (len(targets), 1000)
        and baseline.shape == (1000,),
        "array shape mismatch",
    )
    require(
        ctrl.dtype == y.dtype == genept.dtype == np.float32
        and np.isfinite(ctrl).all()
        and np.isfinite(genept).all()
        and np.isfinite(baseline).all(),
        "invalid input features",
    )
    mapping = {g: i for i, g in enumerate(inputs)}
    pert = np.full((len(targets) + 1, 2), -1, dtype=np.int64)
    pert[:-1, 0] = [mapping[t] for t in targets]
    norms = np.linalg.norm(genept[pert[:-1, 0]], axis=1)
    outside = np.ones(len(inputs), dtype=bool)
    outside[pert[:-1, 0]] = False
    require(
        np.allclose(norms, 1, rtol=0, atol=1e-4) and not genept[outside].any(),
        "expected unit-length target vectors and zeros off target",
    )
    embeddings, _ = pretrained_gene_embeddings(inputs, directory=CHECKPOINT)
    pool = np.random.default_rng(SEED + 20000).choice(len(ctrl), POOL, replace=len(ctrl) < POOL)
    # Same SeedSequence as PerturbationDataset.set_epoch(0), once for each cell_y row.
    pairing = np.fromiter(
        (
            np.random.default_rng(np.random.SeedSequence([PAIR_SEED, 0, row])).integers(len(ctrl))
            for row in range(len(labels))
        ),
        dtype=np.int64,
        count=len(labels),
    )
    return SimpleNamespace(
        targets=targets,
        folds=folds,
        labels=labels,
        cell_y=y,
        truth=truth,
        baseline=baseline,
        ctrl=ctrl,
        x=torch.from_numpy(ctrl).cuda(),
        perturbations=torch.from_numpy(pert).cuda(),
        pool=pool,
        pairing=pairing,
        embeddings=embeddings,
        genept=torch.from_numpy(genept),
        prior=dict(
            nonzero_targets=len(norms),
            n_targets=len(targets),
            nonzero_norm_range=[float(norms.min()), float(norms.max())],
            frozen_scgpt_sha256=array_sha(embeddings.detach().cpu().numpy()),
        ),
    )


def training_data(data, split):
    cells = np.flatnonzero(split[data.labels] == 0)
    nc, sentinel = len(data.ctrl), len(data.targets)
    ids = np.r_[data.labels[cells], np.full(nc, sentinel, dtype=np.int64)]
    unique, counts = np.unique(ids, return_counts=True)
    rows = np.r_[cells, len(data.labels) + np.arange(nc)]
    sampler = SimpleNamespace(
        train_rows=rows,
        train_condition_ids=ids,
        condition_ids=unique,
        condition_counts=counts,
        control_condition_id=sentinel,
        n_conditions=len(unique),
        n_train_cells=len(rows),
    )
    paired = np.r_[data.pairing[cells], np.arange(nc)]
    xy = np.concatenate((data.cell_y[cells], data.ctrl[:, :1000]), axis=0)
    require(np.isfinite(xy).all(), "nonfinite training expression")
    require(np.array_equal(unique[:-1], np.flatnonzero(split == 0)), "train/held target leakage")
    return SimpleNamespace(
        sampler=sampler,
        pairing=torch.from_numpy(paired).cuda(),
        p=data.perturbations.index_select(0, torch.from_numpy(ids).cuda()),
        y=torch.from_numpy(xy).cuda(),
        n=len(rows),
        n_pert=len(cells),
        pair_sha=array_sha(paired),
        row_sha=array_sha(rows),
    )


@torch.inference_mode()
def predict(model, controls, pert):
    model.eval()
    n = len(pert)
    # Each target receives the very same ordered pool. No outcomes are passed.
    pool_idx = torch.arange(POOL, device="cuda").repeat(n)
    expanded = pert.repeat_interleave(POOL, dim=0)
    out = torch.empty((n * POOL, 1000), device="cuda", dtype=torch.float32)
    for start in range(0, len(out), BATCH):
        sl = slice(start, start + BATCH)
        out[sl] = model(controls.index_select(0, pool_idx[sl]), expanded[sl])
    result = out.view(n, POOL, 1000).mean(1, dtype=torch.float64).cpu().numpy()
    require(np.isfinite(result).all(), "invalid prediction")
    return result


def epoch_step(model, train, optimizer, scaler, epoch):
    plan = list(
        iter_grouped_batches(
            train.sampler, epoch=epoch, seed=SEED, group_size=8, groups_per_batch=16
        )
    )
    sizes = [len(b.dataset_indices) for b in plan]
    order = np.concatenate([b.dataset_indices for b in plan])
    require(
        max(sizes) <= BATCH and np.array_equal(np.sort(order), np.arange(train.n)),
        "epoch plan must cover all fitting cells exactly once",
    )
    model.train()
    squared_error = torch.zeros((), dtype=torch.float64, device="cuda")
    overflows = torch.zeros((), dtype=torch.int64, device="cuda")
    for ix in torch.from_numpy(order).cuda().split(sizes):
        x = train.controls.index_select(0, train.pairing.index_select(0, ix))
        p = train.p.index_select(0, ix)
        y = train.y.index_select(0, ix)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.float16):
            pred = model(x, p)
        raw = (pred.float() - y).square().mean(1).sum()
        # Original grouped_loss cell_mse uses fixed epoch normalization.
        loss = raw * (len(plan) / train.n)
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        overflows += ~torch.isfinite(norm)
        scaler.step(optimizer)
        scaler.update()
        squared_error += raw.detach()
    value = float(squared_error) / train.n
    require(math.isfinite(value), "nonfinite training loss")
    return dict(
        train_cell_mse=value,
        n_train_cells=train.n,
        n_batches=len(plan),
        nonfinite_grad_batches=int(overflows),
        plan_sha256=array_sha(order),
    )


def run_fold(data, f, hashes):
    weights, output, record = paths(f)
    started, start_utc = time.monotonic(), utc()
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)
    torch.cuda.reset_peak_memory_stats()
    split = data.folds[f]
    train_idx, val_idx, test_idx = (np.flatnonzero(split == v) for v in range(3))
    train = training_data(data, split)
    train.controls = data.x
    val_truth = data.truth[val_idx].astype(np.float64) - data.baseline
    require(np.isfinite(val_truth).all(), "invalid validation data")
    controls = data.x.index_select(0, torch.from_numpy(data.pool).cuda())
    val_p = data.perturbations.index_select(0, torch.from_numpy(val_idx).cuda())
    model = FunctionalPriorScJev(data.embeddings, data.genept, **ARCH).cuda()
    optimizer = torch.optim.Adam(model.parameters(), lr=PROTOCOL["lr"])
    scheduler = torch.optim.lr_scheduler.StepLR(
        optimizer, step_size=1, gamma=PROTOCOL["step_lr_gamma"]
    )
    scaler = torch.amp.GradScaler("cuda")
    history, best, stale = [], -math.inf, 0
    for epoch in range(1, EPOCHS + 1):
        tick = time.monotonic()
        lr = optimizer.param_groups[0]["lr"]
        row = epoch_step(model, train, optimizer, scaler, epoch)
        val_pred = predict(model, controls, val_p)
        corr = pearson_rows(val_pred - data.baseline, val_truth)
        delta = float(np.nanmean(corr))
        require(math.isfinite(delta), "undefined validation delta Pearson")
        improved = delta > best
        if improved:
            best, best_epoch, best_val, stale = delta, epoch, val_pred, 0
            publish(weights, lambda stream: torch.save(model.state_dict(), stream))
        else:
            stale += 1
        scheduler.step()
        row.update(
            epoch=epoch,
            lr=lr,
            val_delta_pearson=delta,
            n_val_defined=int(np.isfinite(corr).sum()),
            improved=improved,
            stale=stale,
            seconds=time.monotonic() - tick,
        )
        history.append(row)
        print(
            f"fold={f} epoch={epoch} val_delta={delta:.7f} best_epoch={best_epoch} "
            f"stale={stale} seconds={row['seconds']:.2f}",
            flush=True,
        )
        if stale >= PATIENCE:
            break
    # Selection is closed. Export only the unseen predictions, never test metrics.
    train_seconds = time.monotonic() - started
    model.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
    test_p = data.perturbations.index_select(0, torch.from_numpy(test_idx).cuda())
    test_pred = predict(model, controls, test_p)
    publish(
        output,
        lambda stream: np.savez(
            stream, val_idx=val_idx, test_idx=test_idx, val=best_val, test=test_pred
        ),
    )
    report = dict(
        **hashes,
        complete=True,
        fold=f,
        protocol=PROTOCOL,
        history=history,
        prior=data.prior,
        best_epoch=best_epoch,
        best_val_delta_pearson=best,
        epochs_run=len(history),
        start_utc=start_utc,
        end_utc=utc(),
        train_val_seconds=train_seconds,
        total_seconds=time.monotonic() - started,
        train_idx=train_idx.tolist(),
        val_idx=val_idx.tolist(),
        test_idx=test_idx.tolist(),
        n_train_pert_cells=train.n_pert,
        n_controls=len(data.ctrl),
        n_train_cells=train.n,
        control_pool_ids=data.pool.tolist(),
        pairing_sha256=train.pair_sha,
        train_rows_sha256=train.row_sha,
        trainable_parameters=sum(p.numel() for p in model.parameters() if p.requires_grad),
        weights_file=weights.name,
        weights_sha256=digest(weights),
        pred_sha256=digest(output),
        prediction_file=output.name,
        test_scored=False,
        torch_version=str(torch.__version__),
        numpy_version=np.__version__,
        cuda=torch.version.cuda,
        peak_allocated_bytes=torch.cuda.max_memory_allocated(),
    )
    encoded = (json.dumps(report, ensure_ascii=False, allow_nan=False, indent=2) + "\n").encode(
        "utf-8"
    )
    publish(record, lambda stream: stream.write(encoded))
    print(
        f"fold={f} complete best_epoch={best_epoch} seconds={report['total_seconds']:.1f}",
        flush=True,
    )


def main():
    hashes = identity()
    remaining = [f for f in range(5) if not completed(f, hashes)]
    if not remaining:
        return
    require(torch.cuda.is_available(), "CUDA required")
    torch.set_num_threads(8)
    torch.set_float32_matmul_precision("high")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.mha.set_fastpath_enabled(False)
    for folder in (PRED, TABLES):
        folder.mkdir(exist_ok=True, parents=True)
    data = load()
    for f in remaining:
        run_fold(data, f, hashes)


if __name__ == "__main__":
    from layout import prepare_outputs

    prepare_outputs()
    main()
