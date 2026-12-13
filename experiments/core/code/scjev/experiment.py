"""Replay the trained neural branch on a fixed pool of control cells."""

import random
import numpy as np
import torch


def setup(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.set_num_threads(8)
    torch.set_float32_matmul_precision("high")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    # Keep the same SDPA path during training and evaluation, avoid native MHA.
    torch.backends.mha.set_fastpath_enabled(False)


def perturbation_tensor(bundle, conditions, device="cpu"):
    p = np.full((len(conditions), 2), -1, dtype=np.int64)
    for i, c in enumerate(conditions):
        targets = bundle["metadata"]["pert_gene_indices"][c]
        p[i, : len(targets)] = targets
    return torch.tensor(p, device=device)


def control_pool(bundle, seed, n_controls=300):
    rng = np.random.default_rng(seed + 20000)
    n = len(bundle["control_expression"])
    ids = rng.choice(n, n_controls, replace=n < n_controls)
    return np.array(bundle["control_expression"][ids]), ids


@torch.inference_mode()
def predict_conditions(model, bundle, conditions, controls, batch_size=64):
    model.eval()
    device = next(model.parameters()).device
    controls = torch.as_tensor(controls, device=device)
    targets = perturbation_tensor(bundle, conditions, device)
    predictions = []
    for p in targets:
        totals = torch.zeros(bundle["metadata"]["n_output"], device=device, dtype=torch.float64)
        for start in range(0, len(controls), batch_size):
            x = controls[start : start + batch_size]
            totals += model(x, p.expand(len(x), -1)).double().sum(0)
        predictions.append((totals / len(controls)).float().cpu().numpy())
    return np.stack(predictions)
