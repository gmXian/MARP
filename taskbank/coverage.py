from __future__ import annotations

import torch
import torch.nn.functional as F


def normalize_features(features: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    return F.normalize(features, dim=-1, eps=eps)


class CoverageController:
    def __init__(self, mode: str = "hard_cosine"):
        valid_modes = {"hard_cosine", "soft_gaussian", "topk"}
        if mode not in valid_modes:
            raise ValueError(f"Unsupported mode={mode}. Valid: {valid_modes}")
        self.mode = mode

    @staticmethod
    def compute_center_set(query_feats: torch.Tensor, seed_query_ids: list[int] | None = None) -> torch.Tensor:
        if seed_query_ids is None or len(seed_query_ids) == 0:
            raise ValueError("seed_query_ids must be non-empty.")
        centers = query_feats[seed_query_ids]
        return normalize_features(centers)

    @staticmethod
    def pairwise_cosine_similarity_to_centers(query_feats: torch.Tensor, centers: torch.Tensor) -> torch.Tensor:
        query_feats = normalize_features(query_feats)
        centers = normalize_features(centers)
        return query_feats @ centers.t()

    def min_cosine_distance_to_center_set(self, query_feats: torch.Tensor, seed_query_ids: list[int]) -> torch.Tensor:
        centers = self.compute_center_set(query_feats=query_feats, seed_query_ids=seed_query_ids)
        sims_qc = self.pairwise_cosine_similarity_to_centers(query_feats, centers)
        dists_qc = 1.0 - sims_qc
        min_dists, _ = torch.min(dists_qc, dim=1)
        return min_dists

    def weights(self, query_feats: torch.Tensor, rho: float, seed_query_ids: list[int], topk: int | None = None) -> torch.Tensor:
        min_dists = self.min_cosine_distance_to_center_set(query_feats=query_feats, seed_query_ids=seed_query_ids)
        if self.mode == "hard_cosine":
            if float(rho) == 0.0:
                weights = torch.zeros(query_feats.shape[0], device=query_feats.device)
                weights[seed_query_ids] = 1.0
                return weights
            return (min_dists <= rho).float()
        if self.mode == "soft_gaussian":
            sigma = max(float(rho), 1e-6)
            return torch.exp(-(min_dists ** 2) / (2.0 * sigma ** 2))
        if self.mode == "topk":
            if topk is None:
                topk = int(rho)
            topk = max(1, min(int(topk), min_dists.numel()))
            _, idx = torch.topk(-min_dists, k=topk, largest=True)
            weights = torch.zeros_like(min_dists)
            weights[idx] = 1.0
            return weights
        raise RuntimeError("Unreachable")

    @staticmethod
    def designed_coverage_rate(weights: torch.Tensor, threshold: float = 0.0) -> float:
        if weights.numel() == 0:
            return 0.0
        return float((weights > threshold).float().mean().item())


def coverage_regime_from_rate(rate: float) -> str:
    if rate <= 0.001:
        return "single-proxy"
    if rate <= 0.05:
        return "local"
    if rate <= 0.20:
        return "regional"
    return "broad"


def compute_boundary_delta(query_feats: torch.Tensor, rho: float, seed_query_ids: list[int]) -> torch.Tensor:
    controller = CoverageController(mode="hard_cosine")
    min_dists = controller.min_cosine_distance_to_center_set(query_feats=query_feats, seed_query_ids=seed_query_ids)
    return min_dists - float(rho)
