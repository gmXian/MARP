from __future__ import annotations

import os
from typing import Any, Dict

import yaml


class TaskBankConfigError(ValueError):
    pass


def _resolve_path(base_dir: str, value: str | None) -> str | None:
    if value is None:
        return None
    if os.path.isabs(value):
        return value
    return os.path.normpath(os.path.join(base_dir, value))


def _expand_env(value: str | None) -> str | None:
    """Expand ${VAR} / $VAR references so a config can stay machine-independent."""
    if not isinstance(value, str):
        return value
    return os.path.expandvars(value)


def load_retrieval_yaml(config_path: str) -> Dict[str, Any]:
    with open(config_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    if not isinstance(cfg, dict):
        raise TaskBankConfigError("Retrieval config must parse to a dictionary.")

    base_dir = os.path.dirname(os.path.abspath(config_path))
    project_root = os.path.dirname(base_dir)

    resolved = dict(cfg)
    for key in ["train_file", "val_file", "test_file", "image_root"]:
        if key in resolved:
            resolved[key] = _resolve_path(project_root, _expand_env(resolved[key]))

    resolved["_config_path"] = os.path.abspath(config_path)
    resolved["_project_root"] = project_root
    return resolved


def get_split_annotation_path(cfg: Dict[str, Any], split: str) -> str:
    key = {"train": "train_file", "val": "val_file", "test": "test_file"}.get(split)
    if key is None:
        raise TaskBankConfigError(f"Unsupported split: {split}")
    value = cfg.get(key)
    if not value:
        raise TaskBankConfigError(f"Missing {key} in retrieval config.")
    return value


def get_image_root(cfg: Dict[str, Any]) -> str:
    value = cfg.get("image_root")
    if not value:
        raise TaskBankConfigError("Missing image_root in retrieval config.")
    if "$" in value:
        raise TaskBankConfigError(
            f"image_root still contains an unexpanded variable reference: {value!r}. "
            "Set the corresponding environment variable (see env.sh.example), "
            "or pass --image-root explicitly."
        )
    return value
