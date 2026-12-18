from __future__ import annotations

import os
import random
from typing import Optional

import torch
from tqdm import tqdm

from datasets import COCORetrievalIndex
from .coverage import CoverageController, compute_boundary_delta
from .features import FeatureBundle
from .io_utils import ensure_dir, save_json, save_task_folder
from .stats import exact_query_set_ranks_and_scores, summarize_query_set_geometry, summarize_region_metadata, summarize_seed_alignment, summarize_seed_target_relation, summarize_target_on_queries
from .task_schema import TaskMetadata


def _sample_seed_ids(num_images: int, num_seeds: Optional[int], seed: int) -> list[int]:
    ids = list(range(num_images))
    rng = random.Random(seed)
    rng.shuffle(ids)
    if num_seeds is None or num_seeds >= len(ids):
        return ids
    return ids[:num_seeds]


def _sample_targets(seed_image_id: int, num_images: int, targets_per_seed: int, rng: random.Random) -> list[int]:
    pool = [i for i in range(num_images) if i != seed_image_id]
    if targets_per_seed >= len(pool):
        return pool
    return rng.sample(pool, targets_per_seed)


def _active_query_ids(weights: torch.Tensor, active_threshold: float) -> list[int]:
    return torch.where(weights > active_threshold)[0].tolist()


def build_tasks(
    index: COCORetrievalIndex,
    feature_bundle: FeatureBundle,
    output_root: str,
    dataset_name: str,
    split: str,
    coverage_mode: str,
    rho: float,
    topk: Optional[int],
    num_seeds: Optional[int],
    targets_per_seed: int,
    active_threshold: float,
    sampling_seed: int,
    compute_device: str = "cpu",
    query_batch_size: int = 1024,
) -> dict:
    ensure_dir(output_root)
    family_name = "topk" if coverage_mode == "topk" else "radius"
    family_param = topk if coverage_mode == "topk" else rho

    task_root = os.path.join(output_root, family_name, f"{('k' if family_name == 'topk' else 'rho')}_{family_param}")
    ensure_dir(task_root)

    controller = CoverageController(mode=coverage_mode)
    rng = random.Random(sampling_seed)
    seed_ids = _sample_seed_ids(index.num_images, num_seeds=num_seeds, seed=sampling_seed)

    summary = {
        "dataset": dataset_name,
        "split": split,
        "coverage_mode": coverage_mode,
        "coverage_param": family_param,
        "num_seed_images": len(seed_ids),
        "targets_per_seed": targets_per_seed,
        "num_tasks": 0,
    }

    image_feats = feature_bundle.image_feats
    text_feats = feature_bundle.text_feats

    # Pre-move image bank to GPU once to avoid ~26 TB of per-seed CPU→GPU transfers
    use_cuda = compute_device.startswith("cuda") and torch.cuda.is_available()
    device = torch.device(compute_device if use_cuda else "cpu")
    image_bank_gpu = image_feats.to(device=device, dtype=torch.float32, non_blocking=use_cuda)
    text_feats_gpu = text_feats.to(device=device, dtype=torch.float32, non_blocking=use_cuda)

    manifest = []
    task_counter = 0

    for seed_image_id in tqdm(seed_ids, desc=f"Building {split} tasks"):
        seed_query_ids = index.img2txt[seed_image_id]
        weights = controller.weights(query_feats=text_feats_gpu, rho=rho, seed_query_ids=seed_query_ids, topk=topk)
        query_ids = _active_query_ids(weights, active_threshold=active_threshold)
        if len(query_ids) == 0:
            continue
        query_texts = [index.texts[qid] for qid in query_ids]
        query_embeds = text_feats_gpu[query_ids]
        region_meta = summarize_region_metadata(weights=weights, active_threshold=active_threshold)
        region_meta["boundary_delta_mean"] = float(compute_boundary_delta(text_feats_gpu, rho=rho, seed_query_ids=seed_query_ids).mean().item())

        target_ids = _sample_targets(seed_image_id=seed_image_id, num_images=index.num_images, targets_per_seed=targets_per_seed, rng=rng)
        selected_image_ids = [seed_image_id] + target_ids
        rank_score_map = exact_query_set_ranks_and_scores(
            query_embeds=query_embeds,
            image_feats=image_feats,
            image_ids=selected_image_ids,
            compute_device=compute_device,
            query_batch_size=query_batch_size,
            image_bank_gpu=image_bank_gpu,
        )
        seed_ranks, seed_scores = rank_score_map[seed_image_id]

        for target_image_id in target_ids:
            task_id = f"task_{task_counter:06d}"
            task_dir = os.path.join(task_root, task_id)
            target_ranks, target_scores = rank_score_map[target_image_id]

            extra = {}
            extra.update(region_meta)
            extra.update(summarize_target_on_queries(target_ranks=target_ranks, target_scores=target_scores))
            extra.update(summarize_query_set_geometry(text_feats=text_feats_gpu, query_ids=query_ids, seed_query_ids=seed_query_ids))
            extra.update(summarize_seed_alignment(seed_ranks=seed_ranks, seed_scores=seed_scores))
            extra.update(summarize_seed_target_relation(image_feats=image_bank_gpu, seed_image_id=seed_image_id, target_image_id=target_image_id))

            meta = TaskMetadata(
                task_id=task_id,
                split=split,
                dataset=dataset_name,
                task_family=family_name,
                coverage_mode=coverage_mode,
                coverage_param=family_param,
                seed_image_id=seed_image_id,
                target_image_id=target_image_id,
                seed_image_path=index.image_paths[seed_image_id],
                target_image_path=index.image_paths[target_image_id],
                seed_query_ids=seed_query_ids,
                query_ids=query_ids,
                query_texts=query_texts,
                extra=extra,
            ).to_dict()

            save_task_folder(task_dir=task_dir, meta=meta, query_ids=query_ids, query_texts=query_texts, query_weights=weights[query_ids], query_embeds=query_embeds)
            manifest.append({"task_id": task_id, "task_dir": os.path.relpath(task_dir, output_root), "seed_image_id": seed_image_id, "target_image_id": target_image_id, "num_queries": len(query_ids)})
            task_counter += 1

    summary["num_tasks"] = task_counter
    save_json(os.path.join(task_root, "manifest.json"), manifest)
    save_json(os.path.join(task_root, "summary.json"), summary)
    return {"task_root": task_root, "summary": summary}
