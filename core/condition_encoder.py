from __future__ import annotations

import torch
import torch.nn as nn


class ConditionEncoder(nn.Module):
    def __init__(self, embed_dim: int = 512, hidden_dim: int = 1024, out_dim: int = 512):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(embed_dim * 2, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, out_dim),
        )

    def mean_pool_queries(self, query_embeds: torch.Tensor, query_mask: torch.Tensor) -> torch.Tensor:
        mask = query_mask.float().unsqueeze(-1)
        denom = mask.sum(dim=1).clamp_min(1e-6)
        return (query_embeds * mask).sum(dim=1) / denom

    def forward(self, image_feat: torch.Tensor, query_embeds: torch.Tensor, query_mask: torch.Tensor, query_weights: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        del query_weights
        pooled_queries = self.mean_pool_queries(query_embeds, query_mask)
        cond = self.mlp(torch.cat([image_feat, pooled_queries], dim=-1))
        return cond, pooled_queries
