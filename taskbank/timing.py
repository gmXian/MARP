from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Dict

import torch


@dataclass
class CudaTimer:
    """Synchronized wall-clock timer for CPU/CUDA execution.

    CUDA kernels are asynchronous by default. Synchronization before and after the
    measured region is required to obtain meaningful latency numbers.
    """

    device: torch.device

    def start(self) -> float:
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        return time.perf_counter()

    def stop(self, start_time: float) -> float:
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        return time.perf_counter() - start_time


class GenerationTimer:
    """Accumulates online adversarial generation latency.

    The timer is intended to be placed inside the evaluation loop after a batch is
    already loaded. This avoids counting dataloader and disk I/O time. By default
    the first batch is skipped as a warm-up batch.
    """

    def __init__(self, device: torch.device, warmup_batches: int = 1) -> None:
        self.timer = CudaTimer(device)
        self.warmup_batches = int(warmup_batches)
        self.num_batches_seen = 0
        self.num_timed_batches = 0
        self.num_timed_tasks = 0
        self.total_seconds = 0.0

    def before_batch(self) -> float | None:
        if self.num_batches_seen >= self.warmup_batches:
            return self.timer.start()
        return None

    def after_batch(self, start_time: float | None, batch_size: int) -> None:
        if start_time is not None:
            elapsed = self.timer.stop(start_time)
            self.total_seconds += float(elapsed)
            self.num_timed_batches += 1
            self.num_timed_tasks += int(batch_size)
        self.num_batches_seen += 1

    def summary(self, prefix: str = "generation") -> Dict[str, float | int]:
        per_task_ms = self.total_seconds * 1000.0 / max(self.num_timed_tasks, 1)
        throughput = self.num_timed_tasks / self.total_seconds if self.total_seconds > 0.0 else 0.0
        return {
            f"{prefix}_time_total_s": self.total_seconds,
            f"{prefix}_time_per_task_ms": per_task_ms,
            f"{prefix}_throughput_tasks_per_s": throughput,
            f"{prefix}_num_timed_tasks": self.num_timed_tasks,
            f"{prefix}_num_timed_batches": self.num_timed_batches,
            f"{prefix}_num_batches_seen": self.num_batches_seen,
            f"{prefix}_warmup_batches": self.warmup_batches,
        }
