"""Simulate the cluster locally by spawning N gloo worker processes.

Exercises the full training path (DDP, registry, DistributedSampler sharding,
metric all-reduce, checkpointing) on this PC — no Raspberry Pis required.

Usage::

    python tools/local_sim.py --nproc 4 --config examples/synthetic.yaml

Rank 0 prints metric lines prefixed with ``@METRIC`` (the same protocol the
orchestrator parses over SSH).
"""
from __future__ import annotations

import argparse
import os
import sys
from types import SimpleNamespace

# Ensure the repo root is importable (worker.*, examples.*).
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

import torch.multiprocessing as mp  # noqa: E402


def _worker(rank: int, world_size: int, config_path: str, checkpoint_dir: str,
            master_port: int, capacities=None) -> None:
    os.environ["RANK"] = str(rank)
    os.environ["WORLD_SIZE"] = str(world_size)
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(master_port)
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    # Simulate heterogeneous nodes: each rank advertises a different capacity so
    # the proportional-sharding path can be exercised without real Pis.
    if capacities:
        os.environ["MULTIPI_CAPACITY"] = str(capacities[rank % len(capacities)])

    from worker import distributed as D, train
    from worker.config import load_config

    config = load_config(config_path)
    args = SimpleNamespace(checkpoint_dir=checkpoint_dir, backend="gloo")
    D.setup(backend="gloo")
    try:
        train.run(config, args)
    finally:
        D.cleanup()


def main() -> None:
    parser = argparse.ArgumentParser(description="Local multi-process DDP simulation")
    parser.add_argument("--nproc", type=int, default=2, help="number of simulated Pi workers")
    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoint-dir", default="checkpoints/local_sim")
    parser.add_argument("--master-port", type=int, default=29500)
    parser.add_argument(
        "--capacities", default=None,
        help="comma-separated per-rank capacity weights to simulate uneven RAM, "
             "e.g. '2,2,4,8' (cycled if shorter than --nproc)",
    )
    args = parser.parse_args()

    capacities = [float(x) for x in args.capacities.split(",")] if args.capacities else None

    mp.spawn(
        _worker,
        args=(args.nproc, args.config, args.checkpoint_dir, args.master_port, capacities),
        nprocs=args.nproc,
        join=True,
    )


if __name__ == "__main__":
    main()
