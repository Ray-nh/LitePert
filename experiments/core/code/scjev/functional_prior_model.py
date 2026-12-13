"""Frozen functional-text perturbation conditioning for the scJev backbone.

This isolated experiment changes target identity representations in both
conditioning paths. Output-gene identity and control-context pooling continue
to use the original scGPT embeddings. It does not modify the frozen model.
"""

from __future__ import annotations

import torch
from torch import Tensor, nn

from .scjev_model import ScJev


class FunctionalPriorScJev(ScJev):
    """Project fixed 1536-dimensional target vectors into the original head.

    ``target_embeddings`` follows the same input-gene row order as
    ``input_gene_embeddings`` and is copied into a frozen float32 buffer.
    Symbol resolution, complete target coverage, vector scaling, and the
    true/permuted assignment are the asset loader's responsibility. Input
    vectors are unit-L2 normalized in the frozen asset bank. A fixed sqrt(1536)
    multiplier before projection gives them unit feature RMS, matching the
    scale convention of the scGPT GeneEncoder LayerNorm without fitted values.
    This model
    never permutes target IDs or uses expression labels to construct priors.

    The superclass is initialized before the extra biasless adapter. At a
    fixed seed, all original parameters match the original ScJev model, and
    both experimental arms have identical trainable initialization regardless
    of their frozen vector values. The adapter adds 1536 * d_model parameters.
    """

    TARGET_EMBEDDING_SCALE = 1536**0.5

    def __init__(
        self,
        input_gene_embeddings: Tensor,
        target_embeddings: Tensor,
        n_outputs: int = 1000,
        **original_kwargs,
    ) -> None:
        super().__init__(input_gene_embeddings, n_outputs, **original_kwargs)
        targets = torch.as_tensor(target_embeddings).detach().float().clone()
        if targets.shape != (self.n_inputs, 1536):
            raise ValueError("target_embeddings must have shape [n_inputs, 1536]")
        if not torch.isfinite(targets).all():
            raise ValueError("target_embeddings must be finite")
        self.register_buffer("target_embeddings", targets)
        self.target_embedding_scale = self.TARGET_EMBEDDING_SCALE
        self.target_projection = nn.Linear(1536, self.d_model, bias=False)

    def forward(self, x: Tensor, pert_indices: Tensor) -> Tensor:
        """Predict all genes with the original cell residual and control masks.

        This is the frozen ScJev forward with only target_gene replaced. The
        same projected target vectors feed the target tokens and the global
        perturbation summary. Projection is applied after lookup, avoiding a
        full target-bank projection per batch. No host synchronization occurs
        in the forward path; source identity remains an explicit input index.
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
        target_gene = self.target_projection(
            self.target_embeddings[safe_indices] * self.target_embedding_scale
        )
        valid_float = valid.to(gene.dtype).unsqueeze(-1)
        target_count = valid_float.sum(dim=1).clamp_min(1)
        target_summary = (target_gene * valid_float).sum(dim=1) / target_count.sqrt()
        perturbation = self.perturbation_projection(target_summary)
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
        hidden = self.head(tokens, src_key_padding_mask=padding_mask, is_causal=False)
        residual = self.scorer(hidden[:, -self.n_outputs :]).squeeze(-1)
        return x[:, : self.n_outputs] + residual
