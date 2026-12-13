"""Check core workspace isolation and mapping validation using tiny local data."""

import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np


def expect_error(exception, function, *args):
    try:
        function(*args)
    except exception:
        return
    raise AssertionError(f"Expected {exception.__name__} from {function.__name__}")


def main():
    with TemporaryDirectory(dir=Path(__file__).resolve().parents[1]) as temporary:
        root = Path(temporary)
        inputs, outputs = root / "inputs", root / "outputs"
        os.environ["LITEPERT_ROOT"] = str(inputs)
        os.environ["LITEPERT_CORE_OUT"] = str(outputs)
        import core_paths
        import v2_assets as assets

        assert core_paths.RUN == outputs
        assert assets.B == inputs
        assert assets.T == outputs / "tables"
        assert assets.P == outputs / "pred"
        prior = inputs / "data/functional_prior_v1"
        mechanism = inputs / "data/mechanism_v1"
        prior.mkdir(parents=True)
        assets.A.mkdir(parents=True)
        symbols = np.array(["A", "B"])
        np.savez(prior / "target_bank.npz", canonical_symbols=symbols, normalized_vectors=np.eye(2))
        np.savez(
            mechanism / "fact_bank.npz",
            canonical_symbols=symbols,
            canonical_vectors=np.eye(2).reshape(1, 2, 1, 2),
            mask=np.ones((2, 1)),
        )
        rows = [dict(dataset_gene="A", canonical_symbol="A", bank_row=0),
                dict(dataset_gene="A", canonical_symbol="B", bank_row=1)]
        manifest = {"bundles": {"example": {"input_target_rows": rows}}}
        assets.dump(prior / "manifest.json", manifest)
        assets.dump(assets.A / "go_ontology_index.json",
                    {"terms": {"T": {"obsolete": False, "safe_grouping_parents": []}}})
        annotation = dict(gene="A", go_id="T", unqualified_gene_level=True, note="Δ")
        (assets.A / "target_go_annotations.jsonl").write_text(
            json.dumps(annotation, ensure_ascii=False) + "\n", encoding="utf-8"
        )

        def refresh_hashes():
            checks = {p.relative_to(inputs).as_posix(): assets.sha(p)
                      for p in (inputs / "data").rglob("*") if p.is_file()}
            assets.dump(inputs / "asset_hashes.json", checks)

        refresh_hashes()
        expect_error(ValueError, assets.build)
        assert not outputs.exists()
        rows[1]["dataset_gene"] = "B"
        assets.dump(prior / "manifest.json", manifest)
        refresh_hashes()
        assets.build()
        core_paths.require_run()
        record = assets.T / "feature_assets.json"
        assert assets.js(record)["mapping"] == {"A": 0, "B": 1}
        original = assets.sha(record)
        expect_error(FileExistsError, assets.build)
        expect_error(FileExistsError, assets.write_record, record, {})
        expect_error(FileExistsError, core_paths.new_output, record)
        expect_error(FileExistsError, assets.save_arrays, assets.P / "similarity.npz")
        assert assets.sha(record) == original
        rows[1]["dataset_gene"] = "CHANGED"
        assets.dump(prior / "manifest.json", manifest)
        expect_error(ValueError, core_paths.require_run)
        print("PASS  isolated outputs, UTF-8, mapping conflicts, existing files and changed inputs")


if __name__ == "__main__":
    main()
