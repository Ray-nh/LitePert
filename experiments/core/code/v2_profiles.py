"""Construct split-specific training-response profiles in target columns from published sparse matrices."""

from core_paths import require_run
from v2_assets import save_arrays, write_record
from v2_train import *
from v2_eval import source_paths
import scipy.sparse as sp, h5py


def make():
    records = {}
    for d in SETS:
        path = B / "data/raw" / d / "perturb_processed.h5ad"
        with h5py.File(path, "r") as h:
            x = h["X"]
            assert x.attrs["encoding-type"] == "csr_matrix"
            raw = sp.csr_matrix((x["data"][:], x["indices"][:], x["indptr"][:]), shape=x.attrs["shape"])
        for kind, d2, s, k in jobs():
            if d != d2:
                continue
            root, run = source_paths(kind, d, s)
            meta = js(root / "metadata.json")
            sp0 = js(root / "split.json")
            train = dict(np.load(run / "train_targets.npz"))
            rows = np.load(root / "train_idx.npy")
            original = np.load(root / "original_row_indices.npy")
            cond = np.load(root / "condition_ids.npy")[rows]
            assert np.array_equal(np.sort(train["train_rows"]), np.sort(rows))
            assert not np.intersect1d(rows, np.load(root / "test_idx.npy")).size
            assert not np.intersect1d(rows, np.load(root / "val_idx.npy")).size
            assert len(set(original)) == len(original) and original.min() >= 0
            assert original.max() < raw.shape[0]
            n = len(train["condition_names"])
            label = {value: i for i, value in enumerate(train["condition_ids"])}
            y = np.array([label[c] for c in cond])
            counts = np.bincount(y)
            assert np.array_equal(counts, train["condition_counts"])
            # Only training cells have nonzero coefficients.
            matrix = sp.csr_matrix((1.0 / counts[y], (y, original[rows])), shape=(n, raw.shape[0]))
            z = (matrix @ raw).toarray()
            diff = np.max(np.abs(z[:, meta["output_gene_indices"]] - train["condition_means"]))
            assert diff < 1e-5, (k, diff)
            targets = sorted({g for ix in meta["pert_gene_indices"].values() for g in ix})
            cols = np.array(meta["input_gene_indices"])[targets]
            signal = z[:, cols.clip(min=0)]
            signal[:, cols < 0] = 0
            out = P / (k + "_training_profile.npz")
            save_arrays(
                out,
                targets=targets,
                genes_ok=cols >= 0,
                signal=signal,
                conditions=train["condition_names"],
            )
            records[k] = dict(
                hash=sha(out),
                n_train_cells=len(rows),
                error=float(diff),
                present=int((cols >= 0).sum()),
                targets=len(cols),
            )
            print(k, records[k]["present"], "/", len(cols), diff, flush=True)
        del raw
    write_record(T / "v2_training_profiles.json", records)
    print("PROFILE_DONE")


if __name__ == "__main__":
    require_run()
    make()
