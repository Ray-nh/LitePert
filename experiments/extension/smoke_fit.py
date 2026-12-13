"""Exercise the four matched-target fits on small numerical fixtures, on CPU."""

import os
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np


def main():
    os.environ["LITEPERT_DEVICE"] = "cpu"
    with TemporaryDirectory(dir=Path(__file__).resolve().parent) as run:
        os.environ["LITEPERT_EXTENSION_OUT"] = run
        import torch
        import external_model as transfer
        import knowledge_test as knowledge
        from oof_fit import fit_predict
        from twofactor import ARMS

        torch.set_num_threads(1)
        torch.manual_seed(101)
        rng = np.random.default_rng(123)
        n, outputs = 32, 12
        ids = np.arange(n)
        fit, test = ids[:24], ids[24:]
        z = dict(
            targets=np.array([f"row_{i}" for i in ids]),
            mask=np.zeros((n, outputs), bool),
            control_mean=rng.uniform(size=outputs),
            truth=rng.uniform(size=(n, outputs)),
            count=np.full(n, 40),
            resp=rng.uniform(size=(n, n)),
            xctrl=rng.uniform(size=(31, n)),
            target_loc=ids,
            bank_ix=ids,
            source_delta=rng.normal(size=(n, 16)),
            source_panel=rng.normal(size=(n, outputs)),
        )
        keys = ("pt", "facts", "go", "go_C", "go_F", "go_P", "lex")
        prior = {k: transfer.ten(knowledge.K(rng.normal(size=(n, 8)))) for k in keys}
        # Withheld rows cannot be used to fit the prediction.
        z["truth"][test] = np.nan
        z["resp"][test] = np.nan
        transfer.FAMILY = knowledge.family

        def feature_set(data, fit, query):
            avg, views = transfer.extended(data, fit, query)
            if data.source is not None:
                views.pop("external_cross")
            return avg, views

        knowledge.family = feature_set
        sizes = {}
        for arm, (basis, use_reference) in ARMS.items():
            data = transfer.make(z, prior, 0, fit, test, ids if use_reference else None)
            pred, stack, rank, _, info = fit_predict(data, basis)
            assert pred.shape == (8, outputs) and np.isfinite(pred).all()
            np.testing.assert_allclose(pred, 0.5 * (stack + rank))
            sizes[arm] = len(info["stack"]["weights"])
            assert len(info["folds"]) == 4
        assert sizes == dict(none=9, annotation=25, reference=16, both=32), sizes
    print("Extension CPU fit checks passed for all four crossed feature sets.")


if __name__ == "__main__":
    main()
