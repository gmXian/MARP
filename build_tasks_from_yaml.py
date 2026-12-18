from __future__ import annotations

import argparse
import os

from datasets import load_coco_retrieval_index
from taskbank.config import get_image_root, get_split_annotation_path, load_retrieval_yaml
from taskbank.features import default_openai_cache_dir, load_or_compute_features, normalize_openai_clip_model_name
from taskbank.task_builder import build_tasks


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build MARP tasks from a retrieval YAML config with the OpenAI CLIP feature protocol.")
    parser.add_argument("--config", type=str, required=True, help="Retrieval YAML config. Use configs/Retrieval_flickr.yaml.")
    parser.add_argument("--dataset", type=str, default="coco")
    parser.add_argument("--split", type=str, choices=["train", "val", "test"], required=True)
    parser.add_argument("--output-root", type=str, required=True)
    parser.add_argument("--image-root", type=str, default=None, help="Override image_root from the config.")
    parser.add_argument("--coverage-mode", type=str, choices=["topk", "hard_cosine"], required=True)
    parser.add_argument("--rho", type=float, default=0.0)
    parser.add_argument("--topk", type=int, default=None)
    parser.add_argument("--active-threshold", type=float, default=0.0)
    parser.add_argument("--num-seeds", type=int, default=None, help="Optional subsampling count for seed images. Default: use all images as seeds.")
    parser.add_argument("--targets-per-seed", type=int, default=None)
    parser.add_argument("--sampling-seed", type=int, default=42)
    parser.add_argument("--clip-model", type=str, default="ViT-B/32", help="OpenAI CLIP model name. Use ViT-B/32. Legacy alias openai/clip-vit-base-patch32 is accepted.")
    parser.add_argument("--cache-dir", type=str, default=None, help="Feature cache directory. Default: <output-root>/_cache_clip/<split>/openai_vitb32.")
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--image-batch-size", type=int, default=128)
    parser.add_argument("--text-batch-size", type=int, default=256)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--query-batch-size", type=int, default=1024, help="Exact query batching size used during task-stat computation.")
    parser.add_argument("--force-recompute-features", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.coverage_mode == "topk" and args.topk is None:
        raise ValueError("--topk is required when --coverage-mode=topk")

    clip_model = normalize_openai_clip_model_name(args.clip_model)

    cfg = load_retrieval_yaml(args.config)
    ann_file = get_split_annotation_path(cfg, args.split)
    image_root = args.image_root or get_image_root(cfg)

    if args.targets_per_seed is None:
        targets_per_seed = 5 if args.split == "train" else 2
    else:
        targets_per_seed = args.targets_per_seed

    os.makedirs(args.output_root, exist_ok=True)
    cache_dir = args.cache_dir or default_openai_cache_dir(args.output_root, args.split)

    index = load_coco_retrieval_index(ann_file=ann_file, image_root=image_root)
    feature_bundle = load_or_compute_features(
        index=index,
        cache_dir=cache_dir,
        model_name=clip_model,
        device=args.device,
        image_batch_size=args.image_batch_size,
        text_batch_size=args.text_batch_size,
        num_workers=args.num_workers,
        force_recompute=args.force_recompute_features,
    )

    result = build_tasks(
        index=index,
        feature_bundle=feature_bundle,
        output_root=args.output_root,
        dataset_name=args.dataset,
        split=args.split,
        coverage_mode=args.coverage_mode,
        rho=args.rho,
        topk=args.topk,
        num_seeds=args.num_seeds,
        targets_per_seed=targets_per_seed,
        active_threshold=args.active_threshold,
        sampling_seed=args.sampling_seed,
        compute_device=args.device,
        query_batch_size=args.query_batch_size,
    )
    summary = dict(result["summary"])
    summary.update({
        "clip_backend": "openai",
        "clip_model": clip_model,
        "feature_cache_dir": cache_dir,
        "feature_cache_layout": "full_split_protocol_aligned",
    })
    print(summary)


if __name__ == "__main__":
    main()
