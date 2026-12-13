"""Resolve code, input and run paths independently. Importing this module writes nothing."""

from pathlib import Path
import hashlib
import json
import os

CORE = Path(__file__).resolve().parents[1]
INPUTS = Path(os.environ.get("LITEPERT_ROOT", CORE / "inputs")).expanduser().resolve()
RUN = Path(os.environ.get("LITEPERT_CORE_OUT", CORE)).expanduser().resolve()
OUTPUTS = (RUN / "tables", RUN / "pred", RUN / "evidence")
NEW_RUN = "Choose a fresh LITEPERT_CORE_OUT and start with v2_assets.py."


def check_layout():
    for folder in OUTPUTS:
        if folder.resolve() != folder or folder.is_symlink():
            raise ValueError(f"Refusing linked output directory {folder}. {NEW_RUN}")
        if folder.is_relative_to(INPUTS) or INPUTS.is_relative_to(folder):
            raise ValueError(f"Output and input directories overlap. {NEW_RUN}")


def initialize_run():
    """Only create new run artifacts, even if an interrupted run left files behind."""
    check_layout()
    for folder in OUTPUTS:
        if folder.exists() and (not folder.is_dir() or any(folder.iterdir())):
            raise FileExistsError(f"Output directory already in use: {folder}. {NEW_RUN}")
    for folder in OUTPUTS:
        folder.mkdir(parents=True, exist_ok=True)


def input_stamp():
    """Detect a different input root or ordinary changes to files between CLI stages.

    This inexpensive metadata check supplements the per-artifact SHA-256 checks.
    Store only a digest, never a local path.
    """
    patterns = (
        "asset_hashes.json",
        "data/functional_prior_v1/target_bank.npz",
        "data/functional_prior_v1/manifest.json",
        "data/mechanism_v1/fact_bank.npz",
        "data/mechanism_v1/assets/target_go_annotations.jsonl",
        "data/mechanism_v1/assets/go_ontology_index.json",
        "data/raw/*/perturb_processed.h5ad",
        "data/processed/*/seed[123]/*",
        "data/mechanism_v1/processed/*/seed[123]/*",
        "results/functional_prior_v1/*/functional_true/seed[123]/*",
        "results/mechanism_v1/*/functional_reference/seed[123]/*",
    )
    digest = hashlib.sha256(os.fsencode(INPUTS))
    for pattern in patterns:
        for path in sorted(INPUTS.glob(pattern)):
            if path.is_file():
                stat = path.stat()
                row = (path.relative_to(INPUTS).as_posix(), stat.st_size, stat.st_mtime_ns)
                digest.update(json.dumps(row).encode("utf-8"))
    return digest.hexdigest()


def require_run():
    check_layout()
    manifest = RUN / "tables/feature_assets.json"
    if not manifest.is_file():
        raise FileNotFoundError(f"Missing core run manifest. {NEW_RUN}")
    if json.loads(manifest.read_text(encoding="utf-8")).get("input_stamp") != input_stamp():
        raise ValueError(f"Inputs differ from those recorded at initialization. {NEW_RUN}")


def new_output(path):
    if path.exists() or path.is_symlink():
        raise FileExistsError(f"Refusing to reuse {path.name}. {NEW_RUN}")
