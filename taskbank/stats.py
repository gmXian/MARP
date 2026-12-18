from __future__ import annotations

from typing import Dict, Iterable

import torch

from .coverage import coverage_regime_from_rate


def exact_query_set_ranks_and_scores(
    query_embeds: torch.Tensor,
    image_feats: torch.Tensor,
    image_ids: Iterable[int],
    compute_device: str = "cpu",
    query_batch_size: int = 1024,
    image_bank_gpu: torch.Tensor | None = None,
) -> Dict[int, tuple[torch.Tensor, torch.Tensor]]:
    target_ids = list(image_ids)
    if len(target_ids) == 0:
        return {}

    use_cuda = compute_device.startswith("cuda") and torch.cuda.is_available()
    device = torch.device(compute_device if use_cuda else "cpu")

    if image_bank_gpu is not None and image_bank_gpu.device.type == device.type:
        image_bank = image_bank_gpu
    else:
        image_bank = image_feats.to(device=device, dtype=torch.float32, non_blocking=use_cuda)
    query_bank = query_embeds.to(device=device, dtype=torch.float32, non_blocking=use_cuda)
    target_ids_tensor = torch.as_tensor(target_ids, dtype=torch.long, device=device)

    score_chunks = {image_id: [] for image_id in target_ids}
    rank_chunks = {image_id: [] for image_id in target_ids}

    with torch.no_grad():
        for start in range(0, query_bank.size(0), query_batch_size):
            end = min(start + query_batch_size, query_bank.size(0))
            q_chunk = query_bank[start:end]
            sims = q_chunk @ image_bank.t()
            selected = sims.index_select(dim=1, index=target_ids_tensor)
            for j, image_id in enumerate(target_ids):
                scores = selected[:, j]
                ranks = (sims > scores.unsqueeze(1)).sum(dim=1) + 1
                score_chunks[image_id].append(scores.cpu())
                rank_chunks[image_id].append(ranks.cpu())

    return {
        image_id: (torch.cat(rank_chunks[image_id], dim=0), torch.cat(score_chunks[image_id], dim=0))
        for image_id in target_ids
    }


def summarize_target_on_queries(target_ranks: torch.Tensor, target_scores: torch.Tensor) -> dict:
    q_ranks = target_ranks.float()
    q_sims = target_scores.float()
    return {
        "mean_rank_target_on_T": float(q_ranks.mean().item()),
        "median_rank_target_on_T": float(q_ranks.median().item()),
        "hit@1_target_on_T": float((q_ranks <= 1).float().mean().item()),
        "hit@5_target_on_T": float((q_ranks <= 5).float().mean().item()),
        "hit@10_target_on_T": float((q_ranks <= 10).float().mean().item()),
        "hit@50_target_on_T": float((q_ranks <= 50).float().mean().item()),
        "hit@100_target_on_T": float((q_ranks <= 100).float().mean().item()),
        "mean_sim_target_on_T": float(q_sims.mean().item()),
        "std_sim_target_on_T": float(q_sims.std(unbiased=False).item()) if q_sims.numel() > 1 else 0.0,
    }


def summarize_query_set_geometry(text_feats: torch.Tensor, query_ids: list[int], seed_query_ids: list[int]) -> dict:
    q_feats = text_feats[query_ids]
    q_feats = torch.nn.functional.normalize(q_feats, dim=-1)
    seed_feats = torch.nn.functional.normalize(text_feats[seed_query_ids], dim=-1)

    pairwise = q_feats @ q_feats.t()
    if len(query_ids) > 1:
        mask = ~torch.eye(len(query_ids), dtype=torch.bool)
        intra_vals = pairwise[mask]
        intra_mean_cos = float(intra_vals.mean().item())
        intra_std_cos = float(intra_vals.std(unbiased=False).item())
    else:
        intra_mean_cos = 1.0
        intra_std_cos = 0.0

    seed_sims = q_feats @ seed_feats.t()
    min_dists = 1.0 - seed_sims.max(dim=1).values
    return {
        "num_queries": int(len(query_ids)),
        "intra_mean_cos_T": intra_mean_cos,
        "intra_std_cos_T": intra_std_cos,
        "mean_min_dist_to_seed_center": float(min_dists.mean().item()),
        "max_min_dist_to_seed_center": float(min_dists.max().item()),
        "min_min_dist_to_seed_center": float(min_dists.min().item()),
    }


def summarize_seed_alignment(seed_ranks: torch.Tensor, seed_scores: torch.Tensor) -> dict:
    q_ranks = seed_ranks.float()
    sims = seed_scores.float()
    return {
        "seed_mean_sim_to_T": float(sims.mean().item()),
        "seed_mean_rank_on_T": float(q_ranks.mean().item()),
        "seed_hit@1_on_T": float((q_ranks <= 1).float().mean().item()),
        "seed_hit@10_on_T": float((q_ranks <= 10).float().mean().item()),
    }


def summarize_seed_target_relation(image_feats: torch.Tensor, seed_image_id: int, target_image_id: int) -> dict:
    seed_feat = image_feats[seed_image_id]
    target_feat = image_feats[target_image_id]
    cosine = torch.nn.functional.cosine_similarity(seed_feat.unsqueeze(0), target_feat.unsqueeze(0), dim=-1)
    return {"target_seed_image_cosine": float(cosine.item())}


def summarize_region_metadata(weights: torch.Tensor, active_threshold: float = 0.0) -> dict:
    rate = float((weights > active_threshold).float().mean().item()) if weights.numel() > 0 else 0.0
    return {
        "designed_coverage_rate": rate,
        "coverage_regime": coverage_regime_from_rate(rate),
    }
