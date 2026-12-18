from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Dict, List

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import torch
import torch.nn.functional as F

from taskbank.config import get_image_root, load_retrieval_yaml
from taskbank.timing import GenerationTimer
from core.clip_backbone import CLIPBackbone
from core.generator import MARPGenerator
from core.metrics import compute_task_rank_metrics, merge_adv_and_baseline, summarize_records
from core.utils import save_json
from marp.dataset import MARPTaskDataset, build_marp_dataloader
from marp.engine import build_adv_batch
from marp.transforms import build_eval_image_transform


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate MARP with deterministic image preprocessing.")
    parser.add_argument("--config", type=str, default="configs/Retrieval_flickr.yaml")
    parser.add_argument("--task-root", type=str, required=True)
    parser.add_argument("--task-family", type=str, required=True)
    parser.add_argument("--coverage-param", type=str, required=True)
    parser.add_argument("--image-root", type=str, default=None)
    parser.add_argument("--clip-model", type=str, default="ViT-B/32")
    parser.add_argument("--image-bank", type=str, required=True)
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--query-embed-source", type=str, choices=["task_cache", "feature_cache"], default="feature_cache")
    parser.add_argument("--feature-cache-dir", type=str, default=None)
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--epsilon", type=float, default=16.0 / 255.0)
    parser.add_argument("--embed-dim", type=int, default=512)
    parser.add_argument("--output-dir", type=str, required=True)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--timing-warmup-batches", type=int, default=1)
    parser.add_argument("--pin-memory", action="store_true")
    parser.add_argument("--no-pin-memory", dest="pin_memory", action="store_false")
    parser.set_defaults(pin_memory=True)
    return parser.parse_args()


def build_loader(root, task_family, coverage_param, image_root, image_transform, batch_size, num_workers, pin_memory, query_embed_source, feature_cache_dir, limit=None):
    dataset = MARPTaskDataset(
        root=root,
        task_family=task_family,
        coverage_param=coverage_param,
        image_root=image_root,
        image_transform=image_transform,
        query_embed_source=query_embed_source,
        feature_cache_dir=feature_cache_dir,
        image_id_to_index=None,
        limit=limit,
        return_meta=True,
    )
    return build_marp_dataloader(dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=pin_memory)


def load_checkpoint(path: str, model) -> dict:
    payload = torch.load(path, map_location="cpu")
    model.load_state_dict(payload["model"])
    return payload


def main() -> None:
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)
    save_json(os.path.join(args.output_dir, "eval_args.json"), vars(args))

    cfg = load_retrieval_yaml(args.config)
    image_root = args.image_root or get_image_root(cfg)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")

    backbone = CLIPBackbone(openai_model_name=args.clip_model, device=device)
    eval_transform = build_eval_image_transform()
    dataloader = build_loader(
        args.task_root,
        args.task_family,
        args.coverage_param,
        image_root,
        eval_transform,
        args.batch_size,
        args.num_workers,
        args.pin_memory,
        args.query_embed_source,
        args.feature_cache_dir,
        args.limit,
    )
    image_bank = F.normalize(torch.load(args.image_bank, map_location="cpu").to(device), dim=-1)

    model = MARPGenerator(embed_dim=args.embed_dim, condition_dim=args.embed_dim).to(device)
    checkpoint_payload = load_checkpoint(args.checkpoint, model)
    checkpoint_epoch = checkpoint_payload.get("epoch")
    model.eval()
    gen_timer = GenerationTimer(device=device, warmup_batches=args.timing_warmup_batches)

    records: List[Dict[str, float]] = []
    jsonl_path = os.path.join(args.output_dir, "per_task_metrics.jsonl")
    with open(jsonl_path, "w", encoding="utf-8") as fout:
        for batch in dataloader:
            start_time = gen_timer.before_batch()
            outputs = build_adv_batch(model, backbone, batch, device, args.epsilon)
            gen_timer.after_batch(start_time, batch_size=len(batch["task_id"]))
            adv_feats = outputs["adv_image_feat"]
            clean_feats = outputs["image_feat"]
            target_ids = batch["target_image_id"]
            target_indices = batch["target_image_index"]
            for i, task_id in enumerate(batch["task_id"]):
                adv_stats = compute_task_rank_metrics(
                    batch["query_embeds"][i].to(device),
                    batch["query_mask"][i].to(device),
                    batch["query_weights"][i].to(device),
                    adv_feats[i],
                    image_bank,
                    int(target_indices[i].item()),
                    prefix="adv",
                )
                baseline_stats = compute_task_rank_metrics(
                    batch["query_embeds"][i].to(device),
                    batch["query_mask"][i].to(device),
                    batch["query_weights"][i].to(device),
                    clean_feats[i],
                    image_bank,
                    int(target_indices[i].item()),
                    prefix="baseline",
                )
                merged = merge_adv_and_baseline(adv_stats, baseline_stats)
                meta = batch["meta"][i]
                merged.update({
                    "task_id": task_id,
                    "target_image_id": int(target_ids[i].item()),
                    "target_image_index": int(target_indices[i].item()),
                    "noise_linf": float(outputs["noise"][i].abs().max().item()),
                    "noise_l1_mean": float(outputs["noise"][i].abs().mean().item()),
                })
                for keep_key in ["target_image_path", "seed_image_id", "seed_image_path"]:
                    if keep_key in meta:
                        merged[keep_key] = meta[keep_key]
                records.append(merged)
                fout.write(json.dumps(merged, ensure_ascii=False) + "\n")

    summary = summarize_records(records)
    summary.update({
        "checkpoint": args.checkpoint,
        "checkpoint_epoch": int(checkpoint_epoch) if checkpoint_epoch is not None else None,
        "clip_backend": "openai",
        "clip_model": args.clip_model,
        "image_bank": args.image_bank,
        "attack_space": "pixel",
        "training_variant": "marp",
        "eval_preprocess": "resize256_bicubic_centercrop224_totensor",
        "candidate_set_semantics": "replace_original_with_adv",
        "image_bank_layout": "full_split_protocol_aligned",
        "generation_timing_scope": "build_adv_batch: clean CLIP encode + generator forward + noise clamp + adv image construction + adv CLIP encode; excludes image-bank ranking metrics and dataloader I/O",
    })
    summary.update(gen_timer.summary())
    save_json(os.path.join(args.output_dir, "summary.json"), summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
