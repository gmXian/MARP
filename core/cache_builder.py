from __future__ import annotations

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import torch
from PIL import Image
from tqdm import tqdm

from datasets import load_coco_retrieval_index
from taskbank.config import get_image_root, get_split_annotation_path, load_retrieval_yaml
from taskbank.features import normalize_openai_clip_model_name
from core.clip_backbone import CLIPBackbone


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build OpenAI CLIP full-split feature cache aligned with the MARP protocol.")
    parser.add_argument("--config", type=str, required=True, help="Retrieval YAML config. Use configs/Retrieval_flickr.yaml.")
    parser.add_argument("--split", type=str, choices=["train", "val", "test"], required=True)
    parser.add_argument("--clip-model", type=str, default="ViT-B/32", help="OpenAI CLIP model name. Examples: ViT-B/32, ViT-B/16, ViT-L/14, RN50.")
    parser.add_argument("--image-batch-size", type=int, default=128)
    parser.add_argument("--text-batch-size", type=int, default=256)
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--image-root", type=str, default=None, help="Override image_root from the config.")
    parser.add_argument("--output-dir", type=str, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_retrieval_yaml(args.config)
    ann_file = get_split_annotation_path(cfg, args.split)
    image_root = args.image_root or get_image_root(cfg)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")

    clip_model = normalize_openai_clip_model_name(args.clip_model)

    index = load_coco_retrieval_index(ann_file=ann_file, image_root=image_root)
    backbone = CLIPBackbone(
        openai_model_name=clip_model,
        device=device,
    )

    image_chunks = []
    for start in tqdm(range(0, index.num_images, args.image_batch_size), desc="Encode images"):
        end = min(start + args.image_batch_size, index.num_images)
        batch_ids = list(range(start, end))
        batch_images = [Image.open(index.get_image_path(image_id)).convert("RGB") for image_id in batch_ids]
        pixels = backbone.preprocess_pil_batch(batch_images).to(device)
        feats = backbone.encode_image(pixels).float().cpu()
        image_chunks.append(feats)
    image_feats = torch.cat(image_chunks, dim=0)

    text_chunks = []
    for start in tqdm(range(0, index.num_texts, args.text_batch_size), desc="Encode texts"):
        end = min(start + args.text_batch_size, index.num_texts)
        feats = backbone.encode_text(index.texts[start:end]).float().cpu()
        text_chunks.append(feats)
    text_feats = torch.cat(text_chunks, dim=0)

    if image_feats.shape[-1] != text_feats.shape[-1]:
        raise RuntimeError(f"Image/text feature dimensions mismatch: {image_feats.shape[-1]} vs {text_feats.shape[-1]}")
    feat_dim = int(image_feats.shape[-1])

    os.makedirs(args.output_dir, exist_ok=True)
    torch.save(image_feats, os.path.join(args.output_dir, "image_feats.pt"))
    torch.save(text_feats, os.path.join(args.output_dir, "text_feats.pt"))
    meta = {
        "output_dir": args.output_dir,
        "split": args.split,
        "num_images": index.num_images,
        "num_texts": index.num_texts,
        "feature_dim": feat_dim,
        "clip_backend": "openai",
        "clip_model": clip_model,
        "image_preprocess": "resize256_bicubic_centercrop224_totensor_normalize_inside_encoder",
        "layout": "full_split_protocol_aligned",
    }
    with open(os.path.join(args.output_dir, "feature_cache_meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
    print(json.dumps(meta, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
