"""Public replacement for the unavailable historical symbol resolver.

Only exact matches and explicit, user-supplied aliases are accepted.
"""

from __future__ import annotations

import torch


def gene_encoding(genes, vocab, table, aliases=None):
    aliases = {} if aliases is None else aliases
    symbols = list(map(str, genes))
    canonical = [aliases.get(gene, gene) for gene in symbols]
    missing = sorted(set(canonical).difference(vocab))
    if missing:
        raise KeyError(
            f"{len(missing)} symbols absent from the supplied vocabulary. "
            f"Provide explicit aliases in gene_aliases.json. First missing symbols: {missing[:5]}"
        )
    ids = [vocab[name] for name in canonical]
    if any(type(i) is not int or not 0 <= i < len(table) for i in ids):
        raise ValueError("Vocabulary contains an invalid embedding row")
    report = {
        "n_genes": len(symbols),
        "aliases": {g: c for g, c in zip(symbols, canonical) if g != c},
    }
    return torch.tensor(ids, dtype=torch.long), table, report
