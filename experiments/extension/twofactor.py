"""2 x 2 crossed study of explicit annotations and a matched expression resource.
Prior and no-prior arms retain the same text-embedding baseline.
"""

from layout import HERE
import core_kb as c
import external_model as e
import knowledge_test as k
import oof_fit as s
from external_prepare import T, W, TMP, digest, utc
from v2_assets import js, dump
import sys, time, numpy as np, torch

LOCK = T / "factor_freeze.json"
ARMS = {
    "none": ["no_arena", 0],
    "annotation": ["complete", 0],
    "reference": ["no_arena", 1],
    "both": ["complete", 1],
}


def design():
    return dict(
        code={
            q: digest(HERE / q)
            for q in [
                "twofactor.py",
                "oof_fit.py",
                "external_model.py",
                "knowledge_test.py",
                "core_kb.py",
            ]
        },
        core=digest(c.LOCK),
        transfer=digest(e.LOCK),
        index=digest(T / "external_source.json"),
        arms=ARMS,
        inputs="All 843 paired targets, same 5 evaluation partitions and nested 10%, 30%, all train budgets as in the transfer study. Keep controls, active training profiles, GenePT with canonical aliases and a common OOF fitter in every cell. No neural results. RPE1 matched profiles for all test and train targets only when reference factor is on. No test measurements in fitting.",
        factors="Annotation is the direct SC-Arena knowledge feature set from the 18-split follow-up. Reference is the matched same-target RPE1 measurements. Omit external_cross (combines GO and reference explicitly) everywhere to keep a crossed design. All other source components stay identical.",
        primary="At full data, estimate incremental benefit of annotation given reference, and of reference given annotation. Report reductions in mean target MSE relative to the one-factor comparator. Do either sources provide nonredundant information? Use paired bootstrap of 843 targets, 10000 draws, two primary 97.5% intervals (Bonferroni) and ordinary 95% intervals elsewhere.",
        interaction="MSE(both) - MSE(reference) - MSE(annotation) + MSE(none). Positive indicates subadditive reduction on absolute error scale. Also report interaction as a percentage of MSE(none).",
        secondary="Budget dependence, discrimination and prediction of expression changes; conditional MSE differences with test targets removed. Sensitivity only. Post hoc to original datasets and K562 unmatched holdout, designed while matched neural fits were pending, before viewing matched test scores.",
    )


def run():
    assert js(LOCK)["protocol"] == design()
    assert js(c.LOCK)["plan"] == c.protocol()
    assert js(k.LOCK)["plan"] == k.protocol()
    assert js(e.LOCK)["protocol"] == e.signature()
    torch.set_num_threads(3)
    torch.manual_seed(k.SEED)
    (ids, prior), cov = c.assets()
    with np.load(TMP / "dataset.npz") as ar:
        z = {i: ar[i] for i in ar.files if i not in ("cell_y", "cell_label", "genept")}
    assert np.array_equal(z["bank_ix"], [ids[a] for a in z["targets"]])
    e.FAMILY = k.family

    def factor_family(d, fit, q):
        mean, terms = e.extended(d, fit, q)
        if d.source is not None:
            terms.pop("external_cross")
        return mean, terms

    k.family = factor_family
    records = {}
    for f in range(5):
        labels = z["fold"][f]
        test = np.flatnonzero(labels == 2)
        tr = np.flatnonzero(labels == 0)
        tr = tr[np.argsort(z["train_rank"][f, tr])]
        for b, pct in e.BUDGETS.items():
            t = time.perf_counter()
            fit = np.sort(tr[: int(len(tr) * pct)])
            name = f"factor_{f}_{b}"
            fn = T / (name + ".json")
            out = W / "evidence" / (name + ".npz")
            if fn.exists():
                assert js(fn)["lock"] == digest(LOCK) and js(fn)["forecast"] == digest(out)
            else:
                with np.load(W / "evidence" / f"transfer_{f}_{b}.npz") as check:
                    assert np.array_equal(fit, check["train"]) and np.array_equal(
                        test, check["test"]
                    )
                hist = {}
                outputs = {}
                ref = None
                for arm, (views, source) in ARMS.items():
                    d = e.make(z, prior, f, fit, test, np.arange(843) if source else None)
                    y, _, _, gp, meta = s.fit_predict(d, views)
                    if ref is None:
                        ref = gp
                    assert np.allclose(gp, ref, rtol=0, atol=1.0e-11)
                    assert np.isfinite(y).all()
                    hist[arm] = meta
                    outputs[arm] = y
                keys = {a: set(hist[a]["stack"]["weights"]) for a in hist}
                assert keys["both"] == keys["annotation"] | keys["reference"]
                assert keys["none"] == keys["annotation"] & keys["reference"]
                assert all("external_cross" not in names for names in keys.values())
                assert all(hist[a]["folds"] == hist["none"]["folds"] for a in hist)
                np.savez(out, train=fit, test=test, **outputs)
                dump(
                    fn,
                    dict(
                        utc=utc(),
                        lock=digest(LOCK),
                        forecast=digest(out),
                        weights=hist,
                        f=f,
                        budget=b,
                        nfit=len(fit),
                        ntest=len(test),
                    ),
                )
                print(
                    utc(), name, len(fit), len(test), round(time.perf_counter() - t, 2), flush=True
                )
            records[name] = digest(fn)
    dump(
        T / "factor_complete.json",
        dict(utc=utc(), lock=digest(LOCK), records=records, coverage=cov),
    )
    print("FACTOR_DONE", flush=True)


if __name__ == "__main__":
    from layout import prepare_outputs

    prepare_outputs()
    if sys.argv[1] == "freeze":
        assert not LOCK.exists()
        dump(LOCK, dict(utc=utc(), protocol=design()))
        print("FACTOR_LOCK", digest(LOCK), flush=True)
    elif sys.argv[1] == "fit":
        assert not (T / "factor_complete.json").exists()
        run()
    else:
        raise ValueError("freeze or fit")
