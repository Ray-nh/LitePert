"""Train-only targets and complete-cell grouped batches for refinement runs.

This module is NumPy-only and does not change the original benchmark loader.
``build_training_targets(bundle)`` reads expression values only at train_idx.
Split indices (including validation/test indices) are inspected to reject leaks.

``iter_grouped_batches(targets, epoch=..., seed=42)`` yields positions suitable
for indexing ``PerturbationDataset(bundle, 'train', seed=42)``. Every training
cell, including controls and short final groups, appears exactly once per epoch.
Control pairing remains the caller's responsibility; a caller wanting fixed
pairings should leave that dataset's pairing epoch fixed while changing the
grouped iterator's epoch.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
from typing import Any, Iterator, Mapping

import numpy as np


@dataclass(frozen=True)
class TrainingTargets:
    """Rows of condition arrays follow sorted original condition IDs.

    Means and baseline are float32 absolute log-expression profiles, computed
    using float64 accumulation. ``b_train`` is the equal-condition mean of all
    non-control training condition means, not the cell-weighted training mean.
    ``train_rows`` retains the exact order of the original train_idx array.
    ``source_train_rows`` maps those rows to the original raw release when that
    mapping is available. Provenance is JSON serializable and records exact
    retained training/control row IDs as well as their hashes and counts.
    """

    condition_ids: np.ndarray
    condition_names: tuple[str, ...]
    condition_means: np.ndarray
    condition_counts: np.ndarray
    target_indices: np.ndarray
    condition_id_to_row: dict[int, int]
    control_condition_id: int
    control_condition_row: int
    control_mean: np.ndarray
    b_train: np.ndarray
    train_rows: np.ndarray
    train_condition_ids: np.ndarray
    control_rows: np.ndarray
    source_train_rows: np.ndarray | None
    provenance: dict[str, Any]

    @property
    def n_train_cells(self) -> int:
        return len(self.train_rows)

    @property
    def n_conditions(self) -> int:
        return len(self.condition_ids)

    @property
    def n_noncontrol_conditions(self) -> int:
        return self.n_conditions - 1


@dataclass(frozen=True)
class GroupedBatch:
    """One batch of same-condition groups, possibly with repeated conditions.

    Cell arrays have length B; group arrays have length K. ``dataset_indices``
    indexes the training PerturbationDataset; ``original_rows`` indexes the
    full retained expression matrix. ``group_ids`` gives each cell's local
    group in 0..K-1, including separate groups for repeated condition IDs.

    Across the entire epoch, each condition receives total single-cell weight
    1/C and total pseudobulk weight 1/C, where C includes the control condition:
      single_cell_weights[i] = 1 / (C * n_condition)
      pseudobulk_weights[g] = group_sizes[g] / (C * n_condition)
    Sum weighted losses; do not renormalize within each batch. Multiplication
    by n_epoch_batches gives a stable batch-average loss scale. For a pseudobulk
    term excluding control groups, mask ``group_is_control`` and multiply its
    weights by C/(C-1); controls remain in the single-cell term and epoch plan.
    """

    dataset_indices: np.ndarray
    original_rows: np.ndarray
    group_ids: np.ndarray
    cell_condition_ids: np.ndarray
    condition_ids: np.ndarray
    condition_rows: np.ndarray
    group_sizes: np.ndarray
    group_is_control: np.ndarray
    single_cell_weights: np.ndarray
    pseudobulk_weights: np.ndarray
    n_epoch_groups: int
    n_epoch_batches: int


def _integer_vector(values: Any, name: str, n_rows: int) -> np.ndarray:
    result = np.asarray(values)
    if result.ndim != 1 or not np.issubdtype(result.dtype, np.integer):
        raise ValueError(f"{name} must be a one-dimensional integer row array")
    result = np.array(result, dtype=np.int64, copy=True)
    if np.any(result < 0) or np.any(result >= n_rows):
        raise ValueError(f"{name} contains out-of-range rows")
    if len(np.unique(result)) != len(result):
        raise ValueError(f"{name} contains duplicate rows")
    return result


def _row_hash(values: np.ndarray) -> str:
    return hashlib.sha256(np.asarray(values, dtype="<i8").tobytes()).hexdigest()


def build_training_targets(bundle: Mapping[str, Any], *, read_chunk_size: int = 4096) -> TrainingTargets:
    """Compute full training condition means after fail-closed split checks.

    Requires the original prepared bundle schema, including train/val/test
    indices, control_idx, condition IDs and metadata. All retained rows must
    partition exactly once, controls must be wholly in training, and observed
    training condition labels must match the stored training split. No saved
    global means, held-out expression values, or DE ranks are used.
    """
    if not isinstance(read_chunk_size, (int, np.integer)) or read_chunk_size <= 0:
        raise ValueError("read_chunk_size must be a positive integer")
    metadata = bundle["metadata"]
    expression = bundle["expression"]
    n_rows = int(metadata["n_cells"])
    if metadata["n_output"] != 1000 or expression.shape != (n_rows, 1000):
        raise ValueError("Refinement requires exactly 1000 output genes and matching cell count")
    if bundle["condition_ids"].shape != (n_rows,):
        raise ValueError("condition_ids shape differs from the expression row count")
    partitions = {
        name: _integer_vector(bundle[f"{name}_idx"], f"{name}_idx", n_rows)
        for name in ("train", "val", "test")
    }
    train_rows = partitions["train"]
    if not len(train_rows):
        raise ValueError("Training split is empty")
    for first, second in (("train", "val"), ("train", "test"), ("val", "test")):
        if np.intersect1d(partitions[first], partitions[second]).size:
            raise ValueError(f"Split overlap between {first} and {second}; refusing expression access")
    if not np.array_equal(np.sort(np.concatenate(list(partitions.values()))), np.arange(n_rows)):
        raise ValueError("Split indices do not partition every retained cell exactly once")
    declared_controls = _integer_vector(bundle["control_idx"], "control_idx", n_rows)
    if not len(declared_controls) or np.setdiff1d(declared_controls, train_rows).size:
        raise ValueError("Every control row must be in training")

    # Only training labels are indexed. This also supports guarded expression
    # and label objects that reject any attempt to read held-out values.
    train_ids = np.asarray(bundle["condition_ids"][train_rows])
    if train_ids.shape != train_rows.shape or not np.issubdtype(train_ids.dtype, np.integer):
        raise ValueError("Training condition IDs must be one-dimensional integers")
    train_ids = train_ids.astype(np.int64, copy=True)
    names = metadata["conditions"]
    if np.any(train_ids < 0) or np.any(train_ids >= len(names)):
        raise ValueError("Training condition ID is outside the condition registry")
    condition_ids, inverse, counts = np.unique(train_ids, return_inverse=True, return_counts=True)
    condition_names = tuple(names[int(cid)] for cid in condition_ids)
    if set(condition_names) != set(bundle["split"]["train"]):
        raise ValueError("Training condition labels disagree with the stored training split")
    if any(
        metadata["condition_to_id"].get(name) != int(cid)
        for cid, name in zip(condition_ids, condition_names)
    ):
        raise ValueError("Training condition name/ID mapping is inconsistent")
    if "ctrl" not in condition_names or len(condition_names) < 2:
        raise ValueError("Training requires controls and at least one non-control condition")
    control_id = int(metadata["condition_to_id"]["ctrl"])
    control_rows = train_rows[train_ids == control_id].copy()
    if not np.array_equal(np.sort(control_rows), np.sort(declared_controls)):
        raise ValueError("Control row registry disagrees with training condition labels")
    if metadata.get("split_n_cells", {}).get("train", len(train_rows)) != len(train_rows):
        raise ValueError("Training row count disagrees with metadata")
    if metadata.get("split_n_conditions", {}).get("train", len(condition_ids)) != len(condition_ids):
        raise ValueError("Training condition count disagrees with metadata")

    target_indices = np.full((len(condition_ids), 2), -1, dtype=np.int64)
    for row, name in enumerate(condition_names):
        values = np.asarray(metadata["pert_gene_indices"][name], dtype=np.int64)
        if values.ndim != 1 or len(values) > 2 or len(np.unique(values)) != len(values):
            raise ValueError(f"Expected zero to two distinct target indices for {name}")
        if np.any(values < 0) or np.any(values >= len(metadata["input_genes"])):
            raise ValueError(f"Target identity outside input gene registry: {name}")
        if (name == "ctrl") != (len(values) == 0):
            raise ValueError(f"Control/target identity mismatch for {name}")
        target_indices[row, : len(values)] = values

    means64 = np.empty((len(condition_ids), 1000), dtype=np.float64)
    for condition_row in range(len(condition_ids)):
        rows = train_rows[inverse == condition_row]
        total = np.zeros(1000, dtype=np.float64)
        for start in range(0, len(rows), read_chunk_size):
            block = np.asarray(expression[rows[start : start + read_chunk_size]], dtype=np.float64)
            if (
                block.shape != (min(read_chunk_size, len(rows) - start), 1000)
                or not np.isfinite(block).all()
            ):
                raise ValueError("Training expression contains nonfinite values or unexpected shape")
            total += block.sum(axis=0, dtype=np.float64)
        means64[condition_row] = total / len(rows)
    id_to_row = {int(cid): row for row, cid in enumerate(condition_ids)}
    control_condition_row = id_to_row[control_id]
    source_rows = None
    if "original_row_indices" in bundle:
        if bundle["original_row_indices"].shape != (n_rows,):
            raise ValueError("Original source row mapping has an unexpected shape")
        source_rows = np.array(bundle["original_row_indices"][train_rows], dtype=np.int64, copy=True)
    provenance = {
        "fit_split": "train only",
        "dataset": metadata.get("dataset"),
        "seed": metadata.get("seed"),
        "n_output": 1000,
        "n_train_cells": len(train_rows),
        "n_train_conditions": len(condition_ids),
        "n_noncontrol_conditions": len(condition_ids) - 1,
        "n_training_controls": len(control_rows),
        "split_indices_disjoint_and_complete": True,
        "all_controls_in_training": True,
        "expression_values_read": "each train_idx row exactly once; no validation/test expression access",
        "condition_mean_definition": "mean of every training cell in the condition; float64 accumulation, float32 output",
        "b_train_definition": "equal mean of full non-control training condition means",
        "control_mean_definition": "mean of full training control condition; no precomputed global mean used",
        "train_rows": train_rows.tolist(),
        "train_rows_sha256": _row_hash(train_rows),
        "control_rows": control_rows.tolist(),
        "control_rows_sha256": _row_hash(control_rows),
        "condition_ids": condition_ids.tolist(),
        "condition_names": list(condition_names),
        "condition_counts": counts.tolist(),
        "target_indices": target_indices.tolist(),
        "source_train_rows": source_rows.tolist() if source_rows is not None else None,
        "source_train_rows_sha256": _row_hash(source_rows) if source_rows is not None else None,
    }
    return TrainingTargets(
        condition_ids=condition_ids,
        condition_names=condition_names,
        condition_means=means64.astype(np.float32),
        condition_counts=counts.astype(np.int64),
        target_indices=target_indices,
        condition_id_to_row=id_to_row,
        control_condition_id=control_id,
        control_condition_row=control_condition_row,
        control_mean=means64[control_condition_row].astype(np.float32),
        b_train=means64[condition_ids != control_id].mean(axis=0).astype(np.float32),
        train_rows=train_rows,
        train_condition_ids=train_ids,
        control_rows=control_rows,
        source_train_rows=source_rows,
        provenance=provenance,
    )


def _positive_integer(value: int, name: str) -> int:
    if not isinstance(value, (int, np.integer)) or isinstance(value, (bool, np.bool_)) or value <= 0:
        raise ValueError(f"{name} must be a positive integer")
    return int(value)


def grouped_epoch_size(
    targets: TrainingTargets, *, group_size: int = 8, groups_per_batch: int = 16
) -> tuple[int, int]:
    """Return (number_of_groups, number_of_batches) without creating a plan."""
    group_size = _positive_integer(group_size, "group_size")
    groups_per_batch = _positive_integer(groups_per_batch, "groups_per_batch")
    n_groups = int(((targets.condition_counts + group_size - 1) // group_size).sum())
    return n_groups, (n_groups + groups_per_batch - 1) // groups_per_batch


def iter_grouped_batches(
    targets: TrainingTargets,
    *,
    epoch: int,
    seed: int = 42,
    group_size: int = 8,
    groups_per_batch: int = 16,
) -> Iterator[GroupedBatch]:
    """Shuffle cells within each condition, chunk without replacement, shuffle groups.

    Seed/epoch/condition determine each within-condition permutation. A separate
    random stream determines the group order, independent of group batch size.
    Defaults give at most 16 * 8 = 128 cells per batch. The final group of each
    condition and final batch are retained even when shorter than their limits.
    """
    n_groups, n_batches = grouped_epoch_size(
        targets, group_size=group_size, groups_per_batch=groups_per_batch
    )
    for value, name in ((seed, "seed"), (epoch, "epoch")):
        if not isinstance(value, (int, np.integer)) or isinstance(value, (bool, np.bool_)) or value < 0:
            raise ValueError(f"{name} must be a nonnegative integer")
    groups: list[tuple[int, np.ndarray]] = []
    for condition_row, cid in enumerate(targets.condition_ids):
        positions = np.flatnonzero(targets.train_condition_ids == cid)
        rng = np.random.default_rng(np.random.SeedSequence([int(seed), int(epoch), int(cid), 0]))
        shuffled = rng.permutation(positions)
        for start in range(0, len(shuffled), group_size):
            groups.append((condition_row, shuffled[start : start + group_size]))
    rng = np.random.default_rng(np.random.SeedSequence([int(seed), int(epoch), 0x47524F55]))
    order = rng.permutation(len(groups))
    for start in range(0, len(order), groups_per_batch):
        selected = [groups[int(i)] for i in order[start : start + groups_per_batch]]
        condition_rows = np.asarray([row for row, _ in selected], dtype=np.int64)
        sizes = np.asarray([len(positions) for _, positions in selected], dtype=np.int64)
        dataset_indices = np.concatenate([positions for _, positions in selected])
        group_ids = np.repeat(np.arange(len(selected), dtype=np.int64), sizes)
        condition_ids = targets.condition_ids[condition_rows]
        denominators = targets.n_conditions * targets.condition_counts[condition_rows].astype(np.float64)
        yield GroupedBatch(
            dataset_indices=dataset_indices,
            original_rows=targets.train_rows[dataset_indices],
            group_ids=group_ids,
            cell_condition_ids=condition_ids[group_ids],
            condition_ids=condition_ids,
            condition_rows=condition_rows,
            group_sizes=sizes,
            group_is_control=condition_ids == targets.control_condition_id,
            single_cell_weights=(1.0 / denominators)[group_ids],
            pseudobulk_weights=sizes / denominators,
            n_epoch_groups=n_groups,
            n_epoch_batches=n_batches,
        )
