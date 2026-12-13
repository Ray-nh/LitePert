"""Small CPU checks using only synthetic arrays. No network or research data required."""

import os

os.environ["LITEPERT_DEVICE"] = "cpu"

import numpy as np
import torch
from torch.nn.functional import normalize

import pair_study
import v2_model
import v3_model
import v4_train
from scjev.functional_prior_model import FunctionalPriorScJev
from scjev.gene_symbols import gene_encoding
from scjev.metrics import discrimination_scores, pearson_rows
from v5_anchor import apply_anchor


def check_network():
    model = FunctionalPriorScJev(
        torch.randn(24, 8),
        normalize(torch.randn(24, 1536), dim=1),
        n_outputs=8,
        d_model=16,
        n_heads=4,
        n_layers=2,
        dropout=0.0,
    ).eval()
    x = torch.rand(3, 24)
    ids = torch.tensor([[2, -1], [4, 9], [-1, -1]])
    with torch.no_grad():
        y = model(x, ids)
        assert y.shape == (3, 8) and torch.isfinite(y).all()
        torch.testing.assert_close(y, model(x, ids.flip(1)), atol=1e-5, rtol=1e-5)
    rows, _, _ = gene_encoding(["A", "C"], {"A": 1, "B": 0}, x, {"C": "B"})
    assert rows.tolist() == [1, 0]


def check_regressions(rng):
    # Bypass file loading only. Each fitting stage uses the real numerical routines.
    d = object.__new__(v3_model.Data)
    d.n, d.seed = 20, 1
    d.targets = list(range(24))
    d.all = [str(i) for i in d.targets]
    d.Z = np.eye(24)
    d.Zg = v3_model.ten(d.Z)
    d.ctl = rng.random(8)
    d.mask = np.eye(24, 8, dtype=bool)
    d.y = v3_model.ten(rng.random((20, 8)))
    d.stat = v3_model.ten(rng.random((24, 3)))
    d.count = v3_model.ten(np.ones(20))
    d.resp = v3_model.ten(rng.random((20, 24)))
    d.Ks = {
        name: v3_model.flat_profile(v3_model.ten(rng.normal(size=(32, 24))))
        for name in ("pt", "go", "facts", "ctrl")
    }
    train, query = np.arange(20), np.arange(20, 24)
    base = v2_model.forward(d, v2_model.fit_stack(d), query)["stack"]
    stack = v3_model.fit_stack(d)
    rows, order = v4_train.compose(d, stack)
    rank = v4_train.train(d, rows, order, stack)
    ranked = v3_model.forward(d, rank, query)["stack"]
    for output in (base, ranked):
        assert output.shape == (4, 8) and np.isfinite(output).all()
    models = dict(litepert=base, hybrid50=base, stack=base, rank=ranked)
    names = ["A+ctrl", "B+ctrl", "A+B", "C+D"]
    blended, _ = apply_anchor(models, names, lambda _: (base, np.array([0, 0, 1, 0])))
    np.testing.assert_allclose(blended["adaptive"][:2], blended["no_anchor"][:2])
    kernels = {
        k: np.eye(24)
        for k in (
            "id",
            "profile",
            "profile_product",
            "amplitude",
            "prior",
            "prior_product",
            "joint",
            "hybrid",
        )
    }
    predictions, _ = pair_study.fit(
        rng.random((24, 8)), kernels, train, query, d.y.numpy(), d.ctl, d.seed
    )
    assert len(predictions) == 6
    assert all(y.shape == (4, 8) and np.isfinite(y).all() for y in predictions.values())


def check_metrics():
    y = np.eye(3)
    np.testing.assert_allclose(pearson_rows(y, y), 1)
    np.testing.assert_allclose(discrimination_scores(y, y), 1)
    np.testing.assert_allclose(discrimination_scores(np.zeros_like(y), y), 2 / 3)


if __name__ == "__main__":
    torch.set_num_threads(1)
    torch.manual_seed(4)
    check_network()
    check_regressions(np.random.default_rng(3))
    check_metrics()
    print("PASS  CPU forward, regression, calibration, pair models, metrics")
