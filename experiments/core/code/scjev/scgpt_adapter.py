"""Read user-supplied scGPT embeddings without loading an external model implementation."""

from __future__ import annotations

import json
import os
from pathlib import Path

import torch
import torch.nn.functional as F

from .gene_symbols import gene_encoding

ROOT = (
    Path(os.environ.get("LITEPERT_ROOT", Path(__file__).resolve().parents[2] / "inputs"))
    .expanduser()
    .resolve()
)


def load_pretrained(directory: str | Path = ROOT / "checkpoints/scgpt"):
    directory = Path(directory)
    config = json.loads((directory / "args.json").read_text(encoding="utf8"))
    vocab = json.loads((directory / "vocab.json").read_text(encoding="utf8"))
    state = torch.load(directory / "best_model.pt", map_location="cpu", weights_only=True)
    return config, vocab, state


def pretrained_gene_embeddings(genes, directory=ROOT / "checkpoints/scgpt"):
    _, vocab, state = load_pretrained(directory)
    aliases_file = Path(directory) / "gene_aliases.json"
    aliases = json.loads(aliases_file.read_text(encoding="utf8")) if aliases_file.exists() else {}
    ids, table, report = gene_encoding(genes, vocab, state["encoder.embedding.weight"], aliases)
    raw = table[ids]
    normalized = F.layer_norm(
        raw, (raw.shape[-1],), state["encoder.enc_norm.weight"], state["encoder.enc_norm.bias"], 1e-5
    )
    return normalized, report
