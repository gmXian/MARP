from __future__ import annotations

import os
from typing import Any, Dict, List, Sequence

import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from core.utils import discover_task_dirs, load_json, load_tensor, resolve_task_root


class MARPTaskDataset(Dataset):
    """Task dataset for MARP.

    Each item keeps the task query set T fixed and samples one augmented target
    image view a(x) through the provided image_transform.
    """

    def __init__(
        self,
        root: str,
        task_family: str,
        coverage_param: str,
        image_root: str,
        image_transform,
        query_embed_source: str = "feature_cache",
        feature_cache_dir: str | None = None,
        image_id_to_index: Dict[int, int] | None = None,
        limit: int | None = None,
        return_meta: bool = True,
    ) -> None:
        if query_embed_source not in {"task_cache", "feature_cache"}:
            raise ValueError(f"Unsupported query_embed_source={query_embed_source}")
        self.root = root
        self.task_family = task_family
        self.coverage_param = coverage_param
        self.image_root = image_root
        self.image_transform = image_transform
        self.query_embed_source = query_embed_source
        self.feature_cache_dir = feature_cache_dir
        self.image_id_to_index = image_id_to_index or {}
        self.return_meta = return_meta
        self._feature_text_feats: torch.Tensor | None = None

        task_root = resolve_task_root(root, task_family, coverage_param)
        self.task_dirs = discover_task_dirs(task_root)
        if limit is not None:
            self.task_dirs = self.task_dirs[: int(limit)]
        if not self.task_dirs:
            raise FileNotFoundError(f"No task directories found under {task_root}")

    def __len__(self) -> int:
        return len(self.task_dirs)

    def _resolve_image_path(self, rel_or_abs: str) -> str:
        return rel_or_abs if os.path.isabs(rel_or_abs) else os.path.join(self.image_root, rel_or_abs)

    def _get_feature_text_feats(self) -> torch.Tensor:
        if self.feature_cache_dir is None:
            raise ValueError("feature_cache_dir is required when query_embed_source='feature_cache'")
        if self._feature_text_feats is None:
            self._feature_text_feats = load_tensor(os.path.join(self.feature_cache_dir, "text_feats.pt")).float()
        return self._feature_text_feats

    def _load_query_embeds(self, task_dir: str) -> torch.Tensor:
        if self.query_embed_source == "task_cache":
            return load_tensor(os.path.join(task_dir, "query_embeds.pt")).float()
        query_ids = load_json(os.path.join(task_dir, "query_ids.json"))
        if isinstance(query_ids, dict) and "query_ids" in query_ids:
            query_ids = query_ids["query_ids"]
        query_ids_tensor = torch.tensor([int(qid) for qid in query_ids], dtype=torch.long)
        text_feats = self._get_feature_text_feats()
        return text_feats[query_ids_tensor].float()

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        task_dir = self.task_dirs[idx]
        task_id = os.path.basename(task_dir)
        meta = load_json(os.path.join(task_dir, "meta.json"))

        target_image_path = self._resolve_image_path(meta["target_image_path"])
        image = Image.open(target_image_path).convert("RGB")
        target_image = self.image_transform(image)

        target_image_id = int(meta["target_image_id"])
        target_image_index = int(self.image_id_to_index.get(target_image_id, target_image_id))

        query_embeds = self._load_query_embeds(task_dir)
        query_weights = load_tensor(os.path.join(task_dir, "query_weights.pt")).float()

        query_texts = None
        query_texts_path = os.path.join(task_dir, "query_texts.json")
        if os.path.isfile(query_texts_path):
            query_texts = load_json(query_texts_path)
            if isinstance(query_texts, dict) and "texts" in query_texts:
                query_texts = query_texts["texts"]

        item: Dict[str, Any] = {
            "task_id": task_id,
            "target_image": target_image,
            "target_image_id": target_image_id,
            "target_image_index": target_image_index,
            "query_embeds": query_embeds,
            "query_weights": query_weights,
            "query_texts": query_texts,
        }
        if self.return_meta:
            item["meta"] = meta
        return item


def marp_collate_fn(batch: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    batch_size = len(batch)
    embed_dim = int(batch[0]["query_embeds"].shape[-1])
    max_queries = max(int(item["query_embeds"].shape[0]) for item in batch)

    target_images = torch.stack([item["target_image"] for item in batch], dim=0)
    target_image_ids = torch.tensor([int(item["target_image_id"]) for item in batch], dtype=torch.long)
    target_image_indices = torch.tensor([int(item["target_image_index"]) for item in batch], dtype=torch.long)

    query_embeds = torch.zeros(batch_size, max_queries, embed_dim, dtype=torch.float32)
    query_weights = torch.zeros(batch_size, max_queries, dtype=torch.float32)
    query_mask = torch.zeros(batch_size, max_queries, dtype=torch.bool)

    task_ids: List[str] = []
    metas: List[Dict[str, Any]] = []
    query_texts: List[Any] = []

    for i, item in enumerate(batch):
        n = int(item["query_embeds"].shape[0])
        query_embeds[i, :n] = item["query_embeds"]
        query_weights[i, :n] = item["query_weights"]
        query_mask[i, :n] = True
        task_ids.append(item["task_id"])
        metas.append(item.get("meta", {}))
        query_texts.append(item.get("query_texts"))

    return {
        "task_id": task_ids,
        "target_image": target_images,
        "target_image_id": target_image_ids,
        "target_image_index": target_image_indices,
        "query_embeds": query_embeds,
        "query_weights": query_weights,
        "query_mask": query_mask,
        "query_texts": query_texts,
        "meta": metas,
    }


def build_marp_dataloader(dataset: MARPTaskDataset, batch_size: int, shuffle: bool, num_workers: int, pin_memory: bool) -> DataLoader:
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=pin_memory,
        collate_fn=marp_collate_fn,
    )
