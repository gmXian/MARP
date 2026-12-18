from __future__ import annotations

from typing import Any, Dict, List

import torch
import torch.nn.functional as F


SUMMARY_EXCLUDE_KEYS = {
    'task_id',
    'target_image_id',
    'target_image_index',
    'seed_image_id',
    'seed_image_path',
    'target_image_path',
    'query_texts',
    'meta',
    'schema_version',
}

UNIFIED_SCHEMA_VERSION = 'm5_metrics_v1'
_EPS = 1e-12


def compute_task_rank_metrics(
    query_embeds: torch.Tensor,
    query_mask: torch.Tensor,
    query_weights: torch.Tensor,
    candidate_feat: torch.Tensor,
    image_bank: torch.Tensor,
    target_image_index: int,
    prefix: str = 'adv',
) -> Dict[str, float]:
    """Compute rank metrics with legacy temporary keys.

    The public output schema is produced by merge_adv_and_baseline(). Keeping this
    function prefix-based avoids touching the ranking computation used by both
    same-source and transfer evaluation.
    """
    del query_weights
    valid = query_mask.bool()
    q = query_embeds[valid].float()
    if q.numel() == 0:
        keys = [
            f'{prefix}_mean_rank_target_on_T',
            f'{prefix}_median_rank_target_on_T',
            f'{prefix}_hit@1_target_on_T',
            f'{prefix}_hit@5_target_on_T',
            f'{prefix}_hit@10_target_on_T',
            f'{prefix}_hit@50_target_on_T',
            f'{prefix}_hit@100_target_on_T',
            f'{prefix}_mean_sim_target_on_T',
            f'{prefix}_std_sim_target_on_T',
        ]
        return {k: float('nan') for k in keys}
    q = F.normalize(q, dim=-1)
    candidate_feat = F.normalize(candidate_feat.float(), dim=-1).view(-1)
    all_scores = q @ image_bank.t()
    if target_image_index < 0 or target_image_index >= image_bank.size(0):
        raise IndexError(f"target_image_index {target_image_index} out of range for image_bank of size {image_bank.size(0)}")
    candidate_scores = q @ candidate_feat
    all_scores[:, target_image_index] = float('-inf')
    greater = (all_scores > candidate_scores.unsqueeze(1)).sum(dim=1)
    ranks = greater + 1
    return {
        f'{prefix}_mean_rank_target_on_T': float(ranks.float().mean().item()),
        f'{prefix}_median_rank_target_on_T': float(ranks.float().median().item()),
        f'{prefix}_hit@1_target_on_T': float((ranks <= 1).float().mean().item() * 100.0),
        f'{prefix}_hit@5_target_on_T': float((ranks <= 5).float().mean().item() * 100.0),
        f'{prefix}_hit@10_target_on_T': float((ranks <= 10).float().mean().item() * 100.0),
        f'{prefix}_hit@50_target_on_T': float((ranks <= 50).float().mean().item() * 100.0),
        f'{prefix}_hit@100_target_on_T': float((ranks <= 100).float().mean().item() * 100.0),
        f'{prefix}_mean_sim_target_on_T': float(candidate_scores.mean().item()),
        f'{prefix}_std_sim_target_on_T': float(candidate_scores.std(unbiased=False).item()),
    }


def _safe_relative_gain(abs_gain: float, clean_value: float) -> float:
    if abs(clean_value) <= _EPS:
        return float('nan')
    return abs_gain / clean_value


def merge_adv_and_baseline(adv: Dict[str, float], baseline: Dict[str, float]) -> Dict[str, Any]:
    """Merge clean/adv metrics into the unified MARP output schema.

    This function intentionally does not expose legacy baseline_* or *_target_on_T
    fields. The underlying rank, hit, and similarity computations are unchanged.
    """
    raw: Dict[str, Any] = {}
    raw.update(adv)
    raw.update(baseline)

    out: Dict[str, Any] = {'schema_version': UNIFIED_SCHEMA_VERSION}

    rank_pairs = [
        ('mean_rank', 'baseline_mean_rank_target_on_T', 'adv_mean_rank_target_on_T'),
        ('median_rank', 'baseline_median_rank_target_on_T', 'adv_median_rank_target_on_T'),
    ]
    for alias, clean_key, adv_key in rank_pairs:
        if clean_key in raw:
            out[f'clean_{alias}'] = raw[clean_key]
        if adv_key in raw:
            out[f'adv_{alias}'] = raw[adv_key]
        if clean_key in raw and adv_key in raw:
            gain_abs = raw[clean_key] - raw[adv_key]
            out[f'gain_abs_{alias}'] = gain_abs
            out[f'gain_rel_{alias}'] = _safe_relative_gain(gain_abs, raw[clean_key])

    for k in [1, 5, 10, 50, 100]:
        clean_key = f'baseline_hit@{k}_target_on_T'
        adv_key = f'adv_hit@{k}_target_on_T'
        if clean_key in raw:
            out[f'clean_hit@{k}'] = raw[clean_key]
        if adv_key in raw:
            out[f'adv_hit@{k}'] = raw[adv_key]
        if clean_key in raw and adv_key in raw:
            out[f'gain_abs_hit@{k}'] = raw[adv_key] - raw[clean_key]

    sim_pairs = [
        ('mean_sim', 'baseline_mean_sim_target_on_T', 'adv_mean_sim_target_on_T'),
        ('std_sim', 'baseline_std_sim_target_on_T', 'adv_std_sim_target_on_T'),
    ]
    for alias, clean_key, adv_key in sim_pairs:
        if clean_key in raw:
            out[f'clean_{alias}'] = raw[clean_key]
        if adv_key in raw:
            out[f'adv_{alias}'] = raw[adv_key]
        if clean_key in raw and adv_key in raw and alias == 'mean_sim':
            out['gain_abs_mean_sim'] = raw[adv_key] - raw[clean_key]

    return out


def summarize_records(records: List[Dict[str, Any]]) -> Dict[str, float]:
    if not records:
        return {'num_tasks': 0.0}
    summary: Dict[str, float] = {'num_tasks': float(len(records))}
    for key in records[0].keys():
        if key in SUMMARY_EXCLUDE_KEYS or key.endswith('_id') or key.endswith('_index') or key.endswith('_path'):
            continue
        vals = [float(r[key]) for r in records if isinstance(r.get(key), (int, float)) and not isinstance(r.get(key), bool)]
        if vals:
            summary[key] = float(sum(vals) / len(vals))
    return summary
