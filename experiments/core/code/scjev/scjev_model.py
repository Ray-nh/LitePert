"""LitePert backbone with a Laya-inspired parallel head and frozen scGPT gene embeddings."""

from __future__ import annotations

import torch
from torch import Tensor, nn


class ScJev(nn.Module):
    """Predict all output genes simultaneously from a control cell and targets.

    Parameters
    ----------
    input_gene_embeddings:
        Frozen, normalized scGPT GeneEncoder outputs, ``[G_in, D_scgpt]``.
        The first ``n_outputs`` rows identify the output genes; subsequent rows
        permit perturbations whose targets are outside the output panel.
    n_outputs:
        Number of leading genes to predict. Production experiments use 1000.
    d_model, n_heads, n_layers:
        Width and depth of the trainable typed marker transformer. The defaults
        implement the two-layer Laya-inspired head used in the main experiment.

    ``forward(x, pert_indices)`` accepts normalized log-expression ``[B, G_in]``
    and target indices ``[B, P]`` in the input gene order, with ``-1`` padding.
    Target ordering carries no meaning. Return values are expression means of
    shape ``[B, n_outputs]``; there is no autoregressive generation or sampling.
    """

    EXPRESSION = 0
    PERTURBATION = 1
    CONTEXT = 2

    def __init__(
        self,
        input_gene_embeddings: Tensor,
        n_outputs: int = 1000,
        d_model: int = 128,
        n_heads: int = 4,
        n_layers: int = 2,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        embeddings = torch.as_tensor(input_gene_embeddings).detach().float().clone()
        if embeddings.ndim != 2 or embeddings.shape[0] == 0:
            raise ValueError("input_gene_embeddings must have shape [G_in, D_scgpt]")
        if not torch.isfinite(embeddings).all():
            raise ValueError("input_gene_embeddings must be finite")
        if not 1 <= n_outputs <= embeddings.shape[0]:
            raise ValueError("n_outputs must lie between 1 and the input gene count")
        if d_model <= 0 or n_heads <= 0 or d_model % n_heads:
            raise ValueError("d_model must be a positive multiple of n_heads")
        if n_layers < 1:
            raise ValueError("n_layers must be positive")
        self.n_outputs = n_outputs
        self.n_inputs = embeddings.shape[0]
        self.d_model = d_model
        self.register_buffer("input_gene_embeddings", embeddings)
        self.gene_projection = nn.Linear(embeddings.shape[1], d_model, bias=False)
        self.value_encoder = nn.Sequential(
            nn.Linear(1, d_model),
            nn.ReLU(),
            nn.Linear(d_model, d_model),
            nn.LayerNorm(d_model),
        )
        self.type_emb = nn.Embedding(3, d_model)
        self.perturbation_projection = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
        )
        self.direct_perturbation = nn.Parameter(torch.empty(d_model))
        nn.init.normal_(self.direct_perturbation, std=0.02)
        self.context_projection = nn.Sequential(
            nn.Linear(d_model + 2, d_model),
            nn.GELU(),
            nn.LayerNorm(d_model),
        )
        layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=4 * d_model,
            dropout=dropout,
            activation="relu",  # Laya DecisionModel uses PyTorch's default.
            batch_first=True,
            norm_first=True,
        )
        self.head = nn.TransformerEncoder(
            layer,
            num_layers=n_layers,
            enable_nested_tensor=False,
        )
        # Independent initializations avoid cloned layers starting identically.
        for head_layer in self.head.layers[1:]:
            head_layer.self_attn._reset_parameters()
            for linear in (head_layer.linear1, head_layer.linear2, head_layer.self_attn.out_proj):
                linear.reset_parameters()
        # Laya's LayerNorm -> Linear -> GELU -> shared scalar marker scorer.
        self.scorer = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Linear(d_model, 1),
        )

    def forward(self, x: Tensor, pert_indices: Tensor) -> Tensor:
        """Return parallel continuous expression means, trained with MSE.

        Callers validate that target indices are either -1 or in [0, G_in).
        Ordinary tensor indexing raises for an out-of-range positive index.
        No device-to-host synchronization is introduced in the hot path.
        """
        if x.ndim != 2 or x.shape[1] != self.n_inputs:
            raise ValueError(f"x must have shape [batch, {self.n_inputs}]")
        if pert_indices.ndim != 2 or pert_indices.shape[0] != x.shape[0]:
            raise ValueError("pert_indices must have shape [batch, perturbations]")
        if pert_indices.dtype != torch.long:
            raise TypeError("pert_indices must have dtype torch.long")

        batch_size = x.shape[0]
        gene = self.gene_projection(self.input_gene_embeddings)
        valid = pert_indices >= 0
        safe_indices = pert_indices.clamp_min(0)
        target_gene = gene[safe_indices]
        valid_float = valid.to(gene.dtype).unsqueeze(-1)
        target_count = valid_float.sum(dim=1).clamp_min(1)
        # Sum/sqrt(count) retains count information and is permutation invariant.
        target_summary = (target_gene * valid_float).sum(dim=1) / target_count.sqrt()
        perturbation = self.perturbation_projection(target_summary)
        # The all-padding control condition has exactly zero perturbation signal.
        perturbation = perturbation * valid.any(dim=1, keepdim=True)

        expression = self.value_encoder(x[:, : self.n_outputs].unsqueeze(-1))
        markers = gene[: self.n_outputs].unsqueeze(0) + expression
        markers = markers + perturbation.unsqueeze(1)
        marker_ids = torch.arange(self.n_outputs, device=x.device)
        directly_perturbed = (
            (pert_indices.unsqueeze(-1) == marker_ids[None, None, :]) & valid.unsqueeze(-1)
        ).any(dim=1)
        markers = markers + directly_perturbed.unsqueeze(-1) * self.direct_perturbation
        markers = markers + self.type_emb.weight[self.EXPRESSION]

        # Control-context pooling sees *all* input genes, including extra targets.
        positive_expression = x.clamp_min(0)
        mass = positive_expression.sum(dim=1, keepdim=True).clamp_min(1e-6)
        pooled = (positive_expression / mass) @ gene
        statistics = torch.stack((x.mean(dim=1), x.std(dim=1, unbiased=False)), dim=-1)
        context = self.context_projection(torch.cat((pooled, statistics), dim=-1))
        context = context + self.type_emb.weight[self.CONTEXT]

        target_values = x.gather(1, safe_indices)
        target_tokens = target_gene + self.value_encoder(target_values.unsqueeze(-1))
        target_tokens = target_tokens + self.type_emb.weight[self.PERTURBATION]
        tokens = torch.cat((context.unsqueeze(1), target_tokens, markers), dim=1)
        padding_mask = torch.cat(
            (
                torch.zeros(batch_size, 1, dtype=torch.bool, device=x.device),
                ~valid,
                torch.zeros(batch_size, self.n_outputs, dtype=torch.bool, device=x.device),
            ),
            dim=1,
        )
        # Every expression marker attends bidirectionally in the same pass.
        hidden = self.head(tokens, src_key_padding_mask=padding_mask, is_causal=False)
        residual = self.scorer(hidden[:, -self.n_outputs :]).squeeze(-1)
        return x[:, : self.n_outputs] + residual


# A descriptive alias is convenient for experiment registries.
ScJevModel = ScJev
