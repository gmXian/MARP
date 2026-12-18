from __future__ import annotations

import json
import os
import random
from typing import Any

import numpy as np
import torch


def ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def save_json(path: str, payload: Any) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)


def set_global_seed(seed: int, deterministic: bool = True) -> None:
    os.environ["PYTHONHASHSEED"] = str(seed)
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)

    if deterministic:
        torch.use_deterministic_algorithms(True)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        if hasattr(torch.backends.cudnn, "allow_tf32"):
            torch.backends.cudnn.allow_tf32 = False
        if hasattr(torch.backends.cuda, "matmul") and hasattr(torch.backends.cuda.matmul, "allow_tf32"):
            torch.backends.cuda.matmul.allow_tf32 = False


def save_task_folder(task_dir: str, meta: dict, query_ids: list[int], query_texts: list[str], query_weights: torch.Tensor, query_embeds: torch.Tensor) -> None:
    ensure_dir(task_dir)
    save_json(os.path.join(task_dir, "meta.json"), meta)
    save_json(os.path.join(task_dir, "query_ids.json"), query_ids)
    save_json(os.path.join(task_dir, "query_texts.json"), query_texts)
    torch.save(query_weights.cpu(), os.path.join(task_dir, "query_weights.pt"))
    torch.save(query_embeds.cpu(), os.path.join(task_dir, "query_embeds.pt"))
