"""Matched warmed inference benchmark on all five K562 folds. No test-label scoring.
The statistical arm recomputes kernel fits and readouts, never uses cached predictions.
"""

from pathlib import Path
import sys, time, random, platform
import external_model as e
import external_neural as n
import torch
import numpy as np
from v2_assets import dump, js
from external_prepare import T, W, TMP, digest, utc

LOCK = T / "joint_freeze.json"
METHODS = ["neural300", "prior300", "base", "mv300", "mv8", "joint300", "joint8", "prior8"]
REPS = 3
SEED = 712128


def protocol():
    return dict(
        benchmark=digest(Path(__file__)),
        source=digest(T / "external_source.json"),
        original=digest(e.LOCK),
        neural=digest(Path(n.__file__)),
        complete_transfer=digest(T / "transfer_complete.json"),
        seed=SEED,
        reps=REPS,
        methods=METHODS,
        prior_lock=digest(T / "prior_freeze.json"),
        prior_runs=[digest(T / f"prior_{i}.json") for i in range(5)],
        original_runs=[digest(T / f"neural_{i}.json") for i in range(5)],
        folds="Same K562 843 targets, same original train, validation and test folds. Zero information from RPE1 expression. Both trained neural variants use frozen checkpoints. 8 is the first eight of each ordered control pool of 300.",
        timing="One dedicated CUDA device. Inputs, weights and fixed prior kernels resident. Each complete block recomputes all eight methods in shuffled order. Reset incremental peak memory, synchronize model and CPU exports. Regression arms include fit, query and composition. No cached forecasts. Excludes checkpoint loading, feature creation, training and development.",
        primary="Exploratory joint8 vs neural300. Report 100*(1 - MSE ratio), paired 95% target bootstrap 10000 draws with seed 121226. Speedup uses summed fold medians. Also report delta Pearson and PDS changes.",
        secondary="joint8 vs joint300. Check if 95% upper limit of relative MSE increase is below 1%. Also joint8 vs mv300, joint8 vs mv8, joint8 vs base, joint300 vs mv300, prior300 vs neural300, prior8 vs prior300. Same fixed folds and held-out forecasts, no broad multiplicity adjustment.",
        scope="Follow-up after original and prior training, pooling and the start of the first speed test. Prior outcomes motivated this combination. No change in control selection, weights or training. Not an independent test cohort.",
    )


def read():
    with np.load(n.DATASET) as ar:
        z = {
            k: ar[k]
            for k in [
                "targets",
                "genes",
                "input_genes",
                "fold",
                "mask",
                "control_mean",
                "truth",
                "count",
                "resp",
                "bank_ix",
                "xctrl",
                "target_loc",
                "genept",
            ]
        }
    inputs = z["input_genes"].tolist()
    emb, _ = n.pretrained_gene_embeddings(inputs, directory=n.CHECKPOINT)
    p = np.full((843, 2), -1, dtype=np.int64)
    p[:, 0] = z["target_loc"]
    return z, emb, torch.from_numpy(p).cuda()


def benchmark(z, emb, p, bank, f):
    meta = js(T / f"neural_{f}.json")
    rec = js(T / f"transfer_{f}_all.json")
    assert rec["lock"] == digest(e.LOCK)
    assert meta["script_sha256"] == digest(Path(n.__file__)) and meta["complete"]
    weight = TMP / f"neural_{f}.pt"
    assert digest(weight) == meta["weights_sha256"]
    nn = n.FunctionalPriorScJev(emb, torch.from_numpy(z["genept"]), **n.ARCH).cuda()
    nn.load_state_dict(torch.load(weight, map_location="cpu", weights_only=True))
    nn.eval()
    alt = js(T / f"prior_{f}.json")
    assert alt["prior_lock"] == digest(T / "prior_freeze.json") and alt["complete"]
    for k in (
        "control_pool_ids",
        "train_idx",
        "val_idx",
        "test_idx",
        "train_rows_sha256",
        "pairing_sha256",
        "trainable_parameters",
    ):
        assert meta[k] == alt[k], k
    pw = TMP / f"prior_{f}.pt"
    assert digest(pw) == alt["weights_sha256"]
    nn_alt = n.FunctionalPriorScJev(emb, torch.from_numpy(z["genept"]), **n.ARCH).cuda()
    nn_alt.load_state_dict(torch.load(pw, map_location="cpu", weights_only=True))
    nn_alt.eval()
    train = np.flatnonzero(z["fold"][f] == 0)
    test = np.flatnonzero(z["fold"][f] == 2)
    assert np.array_equal(train, meta["train_idx"]) and np.array_equal(test, meta["test_idx"])
    d = e.make(z, bank, f, train, test, None)
    fit = np.arange(len(train))
    query = np.arange(len(train), len(train) + len(test))
    co = rec["models"]["base"]["development"]["weights"]
    rank = rec["models"]["base"]["ranking"]["weights"]
    assert set(co) == set(rank) and not any(a.startswith("external") for a in co)
    pool = meta["control_pool_ids"]
    assert len(set(pool)) == 300
    ctrl = torch.from_numpy(z["xctrl"][pool]).cuda()
    pert = p.index_select(0, torch.as_tensor(test, device="cuda"))

    def regression():
        avg, views = e.FAMILY(d, fit, query)
        assert set(co) == set(views)
        mixed = sum(views[a] * (0.5 * (w + rank[a])) for a, w in co.items())
        fix = e.m.self_adjust(d, fit, query)
        return np.where(d.mask[query], fix, (avg + mixed).cpu().numpy())

    @torch.inference_mode()
    def online(name):
        if name == "base":
            return regression()
        n.POOL = 8 if name.endswith("8") else 300
        model = nn_alt if name.startswith(("prior", "joint")) else nn
        pred = n.predict(model, ctrl[: n.POOL], pert)
        if name.startswith(("neural", "prior")):
            return pred
        return 0.1 * pred + 0.9 * regression()

    # Warm up the two batch shapes and every regression branch without test labels.
    with torch.inference_mode():
        for _ in range(2):
            for a in ["base", "mv8", "joint8"]:
                online(a)
        n.POOL = 300
        n.predict(nn, ctrl, pert[:4])
        n.predict(nn_alt, ctrl, pert[:4])
    torch.cuda.synchronize()
    rng = random.Random(SEED + f)
    logs = []
    preds = {}
    max_diff = 0.0
    for rep in range(REPS):
        order = METHODS.copy()
        rng.shuffle(order)
        for j, name in enumerate(order):
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            initial = torch.cuda.memory_allocated()
            tick = time.perf_counter_ns()
            result = online(name)
            torch.cuda.synchronize()
            duration = time.perf_counter_ns() - tick
            peak = torch.cuda.max_memory_allocated()
            assert result.shape == (len(test), 1000) and np.isfinite(result).all()
            if name not in preds:
                preds[name] = result
            diff = float(np.max(abs(result - preds[name])))
            max_diff = max(max_diff, diff)
            assert diff < 2.0e-5
            logs.append(
                dict(
                    fold=f,
                    rep=rep,
                    order=j,
                    method=name,
                    ns=duration,
                    n=len(test),
                    peak=peak,
                    allocated=initial,
                    extra=peak - initial,
                    drift=diff,
                )
            )
        print(
            utc(),
            f,
            rep,
            [(r["method"], round(r["ns"] / 1.0e6, 2)) for r in logs[-len(order) :]],
            flush=True,
        )
    n.POOL = 300
    a = W / f"pred/neural_{f}.npz"
    b = W / f"evidence/transfer_{f}_all.npz"
    assert meta["pred_sha256"] == digest(a) and rec["prediction"] == digest(b)
    with np.load(a) as neural, np.load(b) as base:
        check1 = float(abs(neural["test"] - preds["neural300"]).max())
        check2 = float(abs(0.5 * (base["base_stack"] + base["base_rank"]) - preds["base"]).max())
    assert check1 < 3.0e-5 and check2 < 1.0e-9, (check1, check2)
    assert np.max(abs(0.1 * preds["neural300"] + 0.9 * preds["base"] - preds["mv300"])) < 3.0e-6
    a2 = W / f"pred/prior_{f}.npz"
    assert digest(a2) == alt["pred_sha256"]
    with np.load(a2) as previous:
        check3 = float(abs(previous["test"] - preds["prior300"]).max())
    assert check3 < 3.0e-5, check3
    for tag in ["8", "300"]:
        assert (
            np.max(abs(0.1 * preds["prior" + tag] + 0.9 * preds["base"] - preds["joint" + tag]))
            < 3.0e-6
        )
    out = W / f"evidence/joint_{f}.npz"
    np.savez(out, test=test, **preds)
    return dict(
        utc=utc(),
        lock=digest(LOCK),
        prediction=digest(out),
        neural=digest(T / f"neural_{f}.json"),
        base=digest(T / f"transfer_{f}_all.json"),
        fold=f,
        rows=logs,
        neural_error=check1,
        base_error=check2,
        prior_error=check3,
        prior=digest(T / f"prior_{f}.json"),
        max_repeat_drift=max_diff,
        parameters=meta["trainable_parameters"],
        versions=dict(
            torch=str(torch.__version__),
            cuda=torch.version.cuda,
            numpy=np.__version__,
            python=platform.python_version(),
        ),
    )


def run():
    assert js(LOCK)["plan"] == protocol() and js(e.LOCK)["protocol"] == e.signature()
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("high")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.mha.set_fastpath_enabled(False)
    torch.manual_seed(SEED)
    _, bank = e.m.bank()
    z, emb, p = read()
    jobs = {}
    for f in range(5):
        dest = T / f"joint_{f}.json"
        if not dest.exists():
            dump(dest, benchmark(z, emb, p, bank, f))
        assert js(dest)["lock"] == digest(LOCK) and js(dest)["prediction"] == digest(
            W / f"evidence/joint_{f}.npz"
        )
        jobs[str(f)] = digest(dest)
    dump(T / "joint_complete.json", dict(utc=utc(), lock=digest(LOCK), runs=jobs))
    print("JOINT_DONE", flush=True)


if __name__ == "__main__":
    from layout import prepare_outputs

    prepare_outputs()
    if sys.argv[1] == "freeze":
        assert not LOCK.exists()
        dump(LOCK, dict(utc=utc(), plan=protocol()))
        print("JOINT_LOCK", digest(LOCK), flush=True)
    elif sys.argv[1] == "run":
        run()
    else:
        raise ValueError("freeze or run")
