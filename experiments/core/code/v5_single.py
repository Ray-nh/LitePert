"""Replay only single-component queries on both Norman training protocols, with no held-out labels."""

from core_paths import require_run
from v2_assets import save_arrays
from core_runtime import DEVICE, device_label
from v2_eval import *
from scjev.data import load_dataset
from scjev.experiment import setup, control_pool, predict_conditions
from scjev.functional_prior_model import FunctionalPriorScJev
import torch


def produce(kind, d, s, key):
    root, run = source_paths(kind, d, s)
    meta = js(root / "metadata.json")
    bundle = load_dataset(root)
    spec = js(run / "run.json")
    chk = js(run / "train_complete.json")
    assert sha(run / "best_model.pt") == chk["artifact_sha256"]["best_model.pt"]
    setup(s)
    mat = torch.load(run / "best_model.pt", map_location="cpu", weights_only=True)
    assert mat["run_signature"] == spec["run_signature"]
    state = mat["model"]
    # Restore the frozen identity buffers from the hashed checkpoint for both splits.
    # This requires the FunctionalPriorScJev state-dict layout.
    model = FunctionalPriorScJev(
        state["input_gene_embeddings"],
        state["target_embeddings"],
        n_outputs=1000,
        d_model=128,
        n_heads=4,
        n_layers=2,
        dropout=0.1,
    )
    model.load_state_dict(state, strict=True)
    model = model.to(DEVICE).eval()
    mp = meta["pert_gene_indices"]
    names = sorted([c for c in mp if len(mp[c]) == 1])
    assert len({mp[c][0] for c in names}) == 102
    controls, ids = control_pool(bundle, s, 300)
    result = predict_conditions(model, bundle, names, controls, 64)
    assert np.isfinite(result).all()
    dst = P / f"singles_{key}.npz"
    save_arrays(dst, conditions=names, pred=result, control_ids=ids)
    print(key, len(names), sha(dst), flush=True)


if __name__ == "__main__":
    require_run()
    for k, d, s, key in jobs():
        if d == "norman":
            produce(k, d, s, key)
    print("SINGLE_DONE")
