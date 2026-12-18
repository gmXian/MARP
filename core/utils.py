from __future__ import annotations

import glob
import json
import os
from typing import Any, Dict, List

import torch


def resolve_task_root(root: str, task_family: str, coverage_param: str) -> str:
    return os.path.join(root, task_family, coverage_param)


def discover_task_dirs(root: str) -> List[str]:
    task_dirs = sorted([p for p in glob.glob(os.path.join(root, "task_*")) if os.path.isdir(p)])
    if not task_dirs:
        raise FileNotFoundError(f"No task directories found under: {root}")
    return task_dirs


def load_json(path: str) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def save_json(path: str, payload: Dict[str, Any]) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)


def save_jsonl(path: str, rows: List[Dict[str, Any]]) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def load_tensor(path: str):
    return torch.load(path, map_location="cpu")
