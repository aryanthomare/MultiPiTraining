"""Process-group setup/teardown and rank helpers for gloo-backed DDP.

``torchrun`` populates ``RANK``, ``WORLD_SIZE``, ``MASTER_ADDR`` and
``MASTER_PORT`` in the environment; :func:`setup` simply reads them. We always
use the ``gloo`` backend because the Raspberry Pis are CPU-only (NCCL is
GPU-only) and gloo is the portable CPU/ARM choice that also runs on Windows for
local simulation.
"""
from __future__ import annotations

import os
from datetime import timedelta

import torch
import torch.distributed as dist


def is_distributed() -> bool:
    return dist.is_available() and dist.is_initialized()


def get_rank() -> int:
    return dist.get_rank() if is_distributed() else 0


def get_world_size() -> int:
    return dist.get_world_size() if is_distributed() else 1


def is_master() -> bool:
    return get_rank() == 0


def setup(backend: str = "gloo", timeout_minutes: int = 30) -> None:
    """Initialise the default process group from torchrun's env vars."""
    if dist.is_available() and not dist.is_initialized():
        dist.init_process_group(
            backend=backend,
            timeout=timedelta(minutes=timeout_minutes),
        )
    # The Pi 4 has 4 cores; let intra-op parallelism use them all. torchrun sets
    # OMP_NUM_THREADS in some configs, otherwise fall back to the core count.
    threads = int(os.environ.get("OMP_NUM_THREADS", os.cpu_count() or 1))
    torch.set_num_threads(max(threads, 1))


def cleanup() -> None:
    if dist.is_available() and dist.is_initialized():
        dist.destroy_process_group()
