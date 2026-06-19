"""Cross-rank metric aggregation and a tiny stdout reporting protocol.

Rank 0 prints metric records as single JSON lines prefixed with ``@METRIC ``.
The orchestrator's monitor tails rank 0's stdout over SSH and parses exactly
those lines, ignoring all other torchrun/log noise — so no separate metrics
server or port is needed.
"""
from __future__ import annotations

import json
import sys

import torch
import torch.distributed as dist

from .distributed import get_world_size, is_distributed, is_master

METRIC_PREFIX = "@METRIC "


def all_reduce_mean(value: float) -> float:
    """Average a scalar across all ranks (no-op when running single-process)."""
    if not is_distributed():
        return value
    tensor = torch.tensor([value], dtype=torch.float64)
    dist.all_reduce(tensor, op=dist.ReduceOp.SUM)
    return tensor.item() / get_world_size()


def all_reduce_weighted_mean(value: float, weight: float) -> float:
    """Weighted average of a scalar across ranks (Σ value*weight / Σ weight).

    Used for reporting loss when ranks process different numbers of samples, so
    a bigger-batch node counts proportionally more — matching how the gradient
    is aggregated. Falls back to the raw value when single-process.
    """
    if not is_distributed():
        return value
    tensor = torch.tensor([value * weight, weight], dtype=torch.float64)
    dist.all_reduce(tensor, op=dist.ReduceOp.SUM)
    weighted_sum, total_weight = tensor.tolist()
    return weighted_sum / total_weight if total_weight else value


def emit(record: dict) -> None:
    """Emit a metric record from rank 0 as a parseable JSON line."""
    if is_master():
        sys.stdout.write(METRIC_PREFIX + json.dumps(record) + "\n")
        sys.stdout.flush()
