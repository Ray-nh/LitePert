"""Small deterministic unit checks for the offline analysis. No data or CUDA required."""

from pathlib import Path
from tempfile import TemporaryDirectory
import json
import numpy as np
from score import JOINT, metrics, reductions, timing


def main():
    here = Path(__file__).resolve().parent
    for path in here.glob("*.py"):
        compile(path.read_text(encoding="utf-8"), path.name, "exec")
    # Perfect retrieval and tied targets test the zero-based half-rank convention.
    y = np.array([[0.0, 1.0, 2.0], [2.0, 0.0, 1.0]])
    ctrl = np.zeros(3)
    np.testing.assert_allclose(metrics(y, y, ctrl), [[0.0, 1.0, 1.0]] * 2)
    tied = np.repeat(y[:1], 2, axis=0)
    np.testing.assert_allclose(metrics(tied, tied, ctrl)[:, 2], [0.75, 0.75])
    # A fixed reduction on every test row must survive shared row resampling.
    base = np.arange(1.0, 12.0)
    group = dict(none=base, annotation=0.8 * base, reference=0.5 * base, both=0.4 * base)
    result = reductions(group, "factor", draws=16)
    np.testing.assert_allclose([r["reduction_pct"] for r in result], [20.0, 50.0, 20.0, 50.0])
    np.testing.assert_allclose(result[0]["ci_97_5"], [20.0, 20.0])
    with TemporaryDirectory(dir=here) as td:
        root = Path(td)
        (root / "tables").mkdir()
        for f in range(5):
            rows = [
                dict(fold=f, rep=j, method=a, ns=t)
                for a in JOINT
                for j, t in enumerate((5_000_000, 3_000_000, 90_000_000))
            ]
            (root / "tables" / f"joint_{f}.json").write_text(
                json.dumps(dict(rows=rows)), encoding="utf-8"
            )
        elapsed = timing(root)
        np.testing.assert_allclose(list(elapsed.values()), [0.025] * 8)
    print("Extension checks passed: syntax, metrics, paired bootstrap and fold timing.")


if __name__ == "__main__":
    main()
