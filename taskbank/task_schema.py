from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List


@dataclass
class TaskMetadata:
    task_id: str
    split: str
    dataset: str
    task_family: str
    coverage_mode: str
    coverage_param: float | int
    seed_image_id: int
    target_image_id: int
    seed_image_path: str
    target_image_path: str
    seed_query_ids: List[int]
    query_ids: List[int]
    query_texts: List[str]
    extra: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        payload = asdict(self)
        extra = payload.pop("extra")
        payload.update(extra)
        return payload
