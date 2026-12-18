from __future__ import annotations

import json
import os
from dataclasses import dataclass

import torch
from PIL import Image
from tqdm import tqdm

from datasets import COCORetrievalIndex
from core.clip_backbone import CLIPBackbone


OPENAI_CLIP_ALIASES = {
    "ViT-B/32": "ViT-B/32",
    "ViT-B/16": "ViT-B/16",
    "ViT-L/14": "ViT-L/14",
    "RN50": "RN50",
    "RN101": "RN101",
    "RN50x4": "RN50x4",
    "RN50x16": "RN50x16",
    "RN50x64": "RN50x64",
    "openai/clip-vit-base-patch32": "ViT-B/32",
    "openai_clip-vit-base-patch32": "ViT-B/32",
    "openai_vitb32": "ViT-B/32",
    "openai_vitb32": "ViT-B/32",
    "openai_vitb16": "ViT-B/16",
    "openai_vitl14": "ViT-L/14",
    "openai_rn50": "RN50",
    "openai_rn101": "RN101",
    "openai_rn50x4": "RN50x4",
    "openai_rn50x16": "RN50x16",
    "openai_rn50x64": "RN50x64",
}


@dataclass
class FeatureBundle:
    image_feats: torch.Tensor
    text_feats: torch.Tensor


def normalize_openai_clip_model_name(model_name: str) -> str:
    if model_name in OPENAI_CLIP_ALIASES:
        return OPENAI_CLIP_ALIASES[model_name]
    raise ValueError(
        f"Unsupported CLIP model name for the OpenAI-only MARP pipeline: {model_name}. "
        "Supported examples: ViT-B/32, ViT-B/16, ViT-L/14, RN50, RN101. "
        "The legacy alias openai/clip-vit-base-patch32 is still accepted and mapped to OpenAI CLIP ViT-B/32."
    )


def openai_clip_cache_tag(model_name: str) -> str:
    model_name = normalize_openai_clip_model_name(model_name)
    return "openai_" + model_name.lower().replace("/", "").replace("-", "").replace("@", "_")


def default_openai_cache_dir(output_root: str, split: str) -> str:
    return os.path.join(output_root, "_cache_clip", split, "openai_vitb32")


class CLIPFeatureExtractor:
    def __init__(self, model_name: str = "ViT-B/32", device: str = "cuda:0"):
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")
        self.model_name = normalize_openai_clip_model_name(model_name)
        self.backbone = CLIPBackbone(
            openai_model_name=self.model_name,
            device=self.device,
        )

    @torch.no_grad()
    def encode_texts(self, texts: list[str], batch_size: int = 256) -> torch.Tensor:
        outputs = []
        for start in tqdm(range(0, len(texts), batch_size), desc="Encoding texts"):
            batch = texts[start : start + batch_size]
            feats = self.backbone.encode_text(batch).float().cpu()
            outputs.append(feats)
        return torch.cat(outputs, dim=0)

    @torch.no_grad()
    def encode_images(self, index: COCORetrievalIndex, batch_size: int = 128, num_workers: int = 4) -> torch.Tensor:
        del num_workers
        outputs = []
        for start in tqdm(range(0, index.num_images, batch_size), desc="Encoding images"):
            end = min(start + batch_size, index.num_images)
            batch_ids = list(range(start, end))
            batch_images = [Image.open(index.get_image_path(image_id)).convert("RGB") for image_id in batch_ids]
            pixels = self.backbone.preprocess_pil_batch(batch_images).to(self.device)
            feats = self.backbone.encode_image(pixels).float().cpu()
            outputs.append(feats)
        return torch.cat(outputs, dim=0)


def _write_feature_meta(cache_dir: str, model_name: str, index: COCORetrievalIndex, feature_dim: int) -> None:
    meta = {
        "clip_backend": "openai",
        "clip_model": model_name,
        "image_preprocess": "resize256_bicubic_centercrop224_totensor_normalize_inside_encoder",
        "layout": "full_split_protocol_aligned",
        "num_images": index.num_images,
        "num_texts": index.num_texts,
        "feature_dim": feature_dim,
    }
    with open(os.path.join(cache_dir, "feature_cache_meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)


def load_or_compute_features(
    index: COCORetrievalIndex,
    cache_dir: str,
    model_name: str,
    device: str,
    image_batch_size: int = 128,
    text_batch_size: int = 256,
    num_workers: int = 4,
    force_recompute: bool = False,
) -> FeatureBundle:
    model_name = normalize_openai_clip_model_name(model_name)
    os.makedirs(cache_dir, exist_ok=True)
    image_path = os.path.join(cache_dir, "image_feats.pt")
    text_path = os.path.join(cache_dir, "text_feats.pt")

    if not force_recompute and all(os.path.exists(p) for p in [image_path, text_path]):
        return FeatureBundle(
            image_feats=torch.load(image_path, map_location="cpu").float(),
            text_feats=torch.load(text_path, map_location="cpu").float(),
        )

    extractor = CLIPFeatureExtractor(model_name=model_name, device=device)
    image_feats = extractor.encode_images(index=index, batch_size=image_batch_size, num_workers=num_workers)
    text_feats = extractor.encode_texts(index.texts, batch_size=text_batch_size)
    if image_feats.shape[-1] != text_feats.shape[-1]:
        raise RuntimeError(f"Image/text feature dimensions mismatch: {image_feats.shape[-1]} vs {text_feats.shape[-1]}")

    torch.save(image_feats, image_path)
    torch.save(text_feats, text_path)
    _write_feature_meta(cache_dir=cache_dir, model_name=model_name, index=index, feature_dim=int(image_feats.shape[-1]))
    return FeatureBundle(image_feats=image_feats, text_feats=text_feats)
