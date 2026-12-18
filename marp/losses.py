from __future__ import annotations

import torch
import torch.nn.functional as F


def _select_negative_scores(
    all_scores: torch.Tensor,
    target_index: int,
    negative_mode: str,
    negative_bank_size: int | None,
) -> torch.Tensor:
    """Select negative scores for one task under full/hard/random modes."""
    if target_index < 0 or target_index >= all_scores.size(1):
        raise IndexError(f"target_image_index {target_index} out of range for image_bank of size {all_scores.size(1)}")

    scores = all_scores.clone()
    scores[:, target_index] = float("-inf")
    negative_mode = str(negative_mode).lower()

    if negative_mode == "full":
        return scores

    if negative_mode == "violating":
        return scores

    if negative_bank_size is None or int(negative_bank_size) <= 0:
        raise ValueError("negative_bank_size must be positive when negative_mode is hard or random.")

    bank_size = int(scores.size(1))
    k = min(int(negative_bank_size), bank_size - 1)
    if k <= 0:
        raise ValueError(f"No valid negatives available for bank_size={bank_size} and target_index={target_index}")

    if negative_mode == "hard":
        return torch.topk(scores, k=k, dim=1, largest=True, sorted=False).values

    if negative_mode == "random":
        candidate_indices = torch.arange(bank_size, device=scores.device)
        candidate_indices = candidate_indices[candidate_indices != target_index]
        perm = torch.randperm(candidate_indices.numel(), device=scores.device)[:k]
        selected = candidate_indices[perm]
        return all_scores[:, selected]

    raise ValueError(f"Unsupported negative_mode={negative_mode}. Expected one of: full, hard, random, violating.")


def weighted_query_set_ranking_loss(
    query_embeds: torch.Tensor,
    query_mask: torch.Tensor,
    query_weights: torch.Tensor,
    adv_image_feat: torch.Tensor,
    image_bank: torch.Tensor,
    target_image_indices: torch.Tensor,
    negative_mode: str = "full",
    negative_bank_size: int | None = None,
) -> torch.Tensor:
    """Bank-aware pairwise softplus ranking loss with query weights.

    For each task t=(x,T), this loss encourages the adversarial target image to
    outrank images in the fixed retrieval bank under every valid query in T.

    negative_mode controls the candidate negatives used by the pairwise loss:
      - full: use all non-target images in the bank, reproducing the original MARP loss;
      - hard: use the top-B highest-scoring non-target images for each query;
      - random: uniformly sample B non-target images as a random-negative control;
      - violating: use all currently higher-scoring non-target images, i.e., the
        samples that still rank above the adversarial target for each query.

    Query weights are normalized within each task over valid queries. For TopK-32
    tasks, weights are typically all ones, so this reduces to the standard mean.
    """
    losses = []
    image_bank = image_bank.float()
    adv_image_feat = adv_image_feat.float()
    negative_mode = str(negative_mode).lower()

    for b in range(query_embeds.size(0)):
        valid = query_mask[b]
        q = query_embeds[b][valid].float()
        if q.numel() == 0:
            continue
        weights = query_weights[b][valid].float()
        if weights.numel() != q.size(0):
            raise RuntimeError("query_weights and query_embeds have inconsistent valid lengths")
        weights = torch.clamp(weights, min=0.0)
        if float(weights.sum().item()) <= 0.0:
            weights = torch.ones_like(weights)
        weights = weights / weights.sum().clamp_min(1e-6)

        all_scores = q @ image_bank.t()
        target_scores = q @ adv_image_feat[b]
        target_index = int(target_image_indices[b].item())
        negative_scores = _select_negative_scores(
            all_scores=all_scores,
            target_index=target_index,
            negative_mode=negative_mode,
            negative_bank_size=negative_bank_size,
        )
        pairwise = F.softplus(negative_scores - target_scores.unsqueeze(1))

        if negative_mode == "violating":
            violating_mask = negative_scores > target_scores.unsqueeze(1)
            violating_counts = violating_mask.float().sum(dim=1)
            query_loss = (pairwise * violating_mask.float()).sum(dim=1) / violating_counts.clamp_min(1.0)
            query_loss = torch.where(violating_counts > 0, query_loss, torch.zeros_like(query_loss))
        else:
            query_loss = pairwise.mean(dim=1)
        losses.append((query_loss * weights).sum())

    if not losses:
        return adv_image_feat.new_tensor(0.0)
    return torch.stack(losses).mean()
