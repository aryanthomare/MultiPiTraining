"""Heterogeneous data-parallel helpers: size each rank's work to its capacity.

The Pis have different amounts of RAM, so an equal data/compute split wastes the
big nodes and bottlenecks on the small ones. This module makes any mix of Pi
sizes train together *without biasing the model*:

1. **Capacity weights** — each rank's weight defaults to its total RAM (override
   with ``MULTIPI_CAPACITY``). Ranks all-gather their capacities so every rank
   computes the same global plan.
2. **Proportional batch size** — rank *i* gets a per-step batch ``b_i`` ∝ its
   weight. The number of optimizer steps per epoch is identical across ranks
   (gloo all-reduce is a lockstep collective — unequal step counts deadlock), so
   over an epoch rank *i* processes ``steps × b_i`` samples ∝ its capacity.
3. **Unbiased aggregation** — DDP averages gradients uniformly (÷ world_size),
   which over-weights small-batch ranks. Scaling rank *i*'s loss by
   ``n · b_i / B`` (B = Σ b_i) turns that uniform mean into the ``b_i / B``
   weighted mean, so the update equals plain SGD over the combined global batch.

With equal capacities this reduces to ordinary uniform DDP (``b_i = batch_size``,
scale ``1.0``), so homogeneous clusters are unaffected.
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from typing import List, Sequence

import torch
import torch.distributed as dist
from torch.utils.data import Sampler


def node_capacity() -> float:
    """This node's capacity weight — total RAM in bytes by default.

    Override with the ``MULTIPI_CAPACITY`` env var (any positive number): set it
    per node to weight by something other than RAM, or to simulate differently
    sized nodes during local testing.
    """
    override = os.environ.get("MULTIPI_CAPACITY")
    if override:
        try:
            value = float(override)
            if value > 0:
                return value
        except ValueError:
            pass
    # Linux: MemTotal from /proc/meminfo (kB -> bytes).
    try:
        with open("/proc/meminfo", "r", encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("MemTotal:"):
                    return float(line.split()[1]) * 1024.0
    except OSError:
        pass
    # Non-Linux (e.g. Windows local sim) or unreadable: fall back to psutil, then
    # a constant. All-equal capacities just yield a uniform split.
    try:
        import psutil  # type: ignore

        return float(psutil.virtual_memory().total)
    except Exception:  # noqa: BLE001
        return 1.0


def gather_capacities(local_capacity: float, world_size: int) -> List[float]:
    """All-gather each rank's capacity so every rank builds the same plan."""
    if world_size <= 1 or not (dist.is_available() and dist.is_initialized()):
        return [local_capacity]
    local = torch.tensor([local_capacity], dtype=torch.float64)
    gathered = [torch.zeros_like(local) for _ in range(world_size)]
    dist.all_gather(gathered, local)
    return [float(t.item()) for t in gathered]


@dataclass
class HeteroPlan:
    capacities: List[float]
    batch_sizes: List[int]    # per-rank per-step batch size (∝ capacity)
    steps: int                # optimizer steps per epoch — identical across ranks
    loss_scales: List[float]  # per-rank gradient/loss weight for unbiased averaging
    global_batch: int         # Σ batch_sizes (the effective per-step batch)

    def samples_per_epoch(self) -> int:
        return self.steps * self.global_batch


def build_plan(capacities: Sequence[float], base_batch_size: int, dataset_len: int) -> HeteroPlan:
    """Turn per-rank capacities into per-rank batch sizes, step count and scales.

    ``base_batch_size`` is interpreted as the *reference per-rank* batch (as in a
    uniform run); the global per-step batch target is ``base_batch_size * n`` and
    is redistributed across ranks by capacity. Equal capacities therefore give
    back ``b_i = base_batch_size`` exactly.
    """
    n = len(capacities)
    total = sum(capacities) or float(n)
    weights = [c / total for c in capacities]

    target_global = max(base_batch_size * n, n)  # at least 1 sample per rank
    batch_sizes = [max(1, round(target_global * w)) for w in weights]
    global_batch = sum(batch_sizes)

    # Equal steps per rank (lockstep collective). Floor so we never run past the
    # dataset; guarantee at least one step even for tiny datasets.
    steps = max(1, dataset_len // global_batch)

    # n * b_i / B converts DDP's uniform (1/n) gradient mean into the b_i/B
    # weighted mean that matches SGD over the combined batch of size B.
    loss_scales = [n * b / global_batch for b in batch_sizes]

    return HeteroPlan(list(capacities), batch_sizes, steps, loss_scales, global_batch)


class ProportionalSampler(Sampler):
    """Hand rank ``rank`` a capacity-sized slice of one shared shuffled order.

    Every rank builds the *identical* permutation (same seed + epoch), then takes
    the contiguous slice reserved for it by the per-rank ``counts``. Slices are
    therefore disjoint and the per-rank length is ``steps * batch_size_i``, so the
    DataLoader yields exactly ``steps`` full batches on every rank.
    """

    def __init__(self, dataset_len: int, counts: Sequence[int], rank: int,
                 shuffle: bool = True, seed: int = 0):
        self.dataset_len = dataset_len
        self.counts = list(counts)
        self.rank = rank
        self.shuffle = shuffle
        self.seed = seed
        self.epoch = 0
        self._start = sum(self.counts[:rank])
        self._n = self.counts[rank]

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def __iter__(self):
        if self.shuffle:
            generator = torch.Generator()
            generator.manual_seed(self.seed + self.epoch)
            perm = torch.randperm(self.dataset_len, generator=generator)
        else:
            perm = torch.arange(self.dataset_len)
        return iter(perm[self._start:self._start + self._n].tolist())

    def __len__(self) -> int:
        return self._n
