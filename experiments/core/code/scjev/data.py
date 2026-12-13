"""Memory mapped perturbation data and deterministic control-cell pairing."""

from __future__ import annotations

from pathlib import Path
from typing import Any
import json

import numpy as np


def load_dataset(path: str | Path) -> dict[str, Any]:
    """Load one prepared dataset/seed without materializing its expression array."""
    root = Path(path)
    result: dict[str, Any] = {"path": root}
    for name in ("metadata", "de_indices", "split"):
        result[name] = json.loads((root / f"{name}.json").read_text(encoding="utf-8"))
    for name in (
        "expression",
        "control_expression",
        "control_mean",
        "input_control_mean",
        "condition_ids",
        "control_idx",
        "train_idx",
        "val_idx",
        "test_idx",
        "original_row_indices",
    ):
        result[name] = np.load(root / f"{name}.npy", mmap_mode="r", allow_pickle=False)
    meta = result["metadata"]
    assert result["expression"].shape == (meta["n_cells"], meta["n_output"])
    assert result["control_expression"].shape[1] == len(meta["input_genes"])
    return result


class PerturbationDataset:
    """Duck-typed PyTorch Dataset; numpy-only loading keeps preparation lightweight.

    Each item is a mapping with x, y, pert_indices (two padded positions), and
    condition_id. Controls map to themselves. Other cells map to random controls
    deterministically for a fixed seed/epoch, independent of worker scheduling.
    """

    def __init__(
        self,
        bundle: dict[str, Any] | str | Path,
        split: str = "train",
        seed: int = 1,
        random_controls: bool = True,
    ) -> None:
        self.bundle = load_dataset(bundle) if isinstance(bundle, (str, Path)) else bundle
        self.indices = self.bundle[f"{split}_idx"]
        self.seed, self.epoch, self.random_controls = seed, 0, random_controls
        self.control_rows = {int(cell): i for i, cell in enumerate(self.bundle["control_idx"])}
        self.perturbations = np.full((len(self.bundle["metadata"]["conditions"]), 2), -1, dtype=np.int64)
        for i, name in enumerate(self.bundle["metadata"]["conditions"]):
            indices = self.bundle["metadata"]["pert_gene_indices"][name]
            if len(indices) > 2:
                raise ValueError(f"Expected at most two targets, got {name}")
            self.perturbations[i, : len(indices)] = indices

    def __len__(self) -> int:
        return len(self.indices)

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def __getitem__(self, index: int) -> dict[str, Any]:
        cell = int(self.indices[index])
        condition = int(self.bundle["condition_ids"][cell])
        if cell in self.control_rows:
            x = self.bundle["control_expression"][self.control_rows[cell]]
        elif self.random_controls:
            # SeedSequence avoids Python's randomized hash and scheduling effects.
            row = np.random.default_rng(np.random.SeedSequence([self.seed, self.epoch, cell])).integers(
                len(self.bundle["control_expression"])
            )
            x = self.bundle["control_expression"][row]
        else:
            x = self.bundle["input_control_mean"]
        return {
            "x": np.array(x, dtype=np.float32),
            "y": np.array(self.bundle["expression"][cell], dtype=np.float32),
            "pert_indices": self.perturbations[condition].copy(),
            "condition_id": condition,
        }
