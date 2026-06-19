"""DDP training loop — the entrypoint torchrun invokes on every Pi.

Run (per node, by the orchestrator) as::

    torchrun --nnodes=4 --nproc_per_node=1 --node_rank=N \
        --master_addr=<pi0-ip> --master_port=29500 \
        -m worker.train --config examples/mnist.yaml --checkpoint-dir checkpoints
"""
from __future__ import annotations

import argparse
import time

import torch
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler

from . import checkpoint, distributed as D, hetero, metrics, registry
from .config import load_config


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="MultiPiTraining DDP worker")
    parser.add_argument("--config", required=True, help="path to a training config YAML")
    parser.add_argument("--checkpoint-dir", default="checkpoints")
    parser.add_argument("--backend", default="gloo")
    return parser.parse_args(argv)


def run(config: dict, args) -> None:
    """Run training assuming the process group is already initialised."""
    device = torch.device("cpu")
    rank, world = D.get_rank(), D.get_world_size()
    train_cfg = config.get("training", {})

    # Build + wrap. DDP broadcasts rank 0's freshly-initialised weights to all
    # ranks at construction, keeping replicas in sync from step 0.
    model = registry.build_model(config).to(device)
    model = DDP(model)
    optimizer = registry.build_optimizer(config, model.parameters())
    loss_fn = registry.build_loss(config)

    # Resume if a checkpoint exists (rank 0 reads + broadcasts to all ranks).
    start_epoch = checkpoint.load(args.checkpoint_dir, model, optimizer, device="cpu")

    dataset = registry.build_dataset(config, train=True)
    base_batch = train_cfg.get("batch_size", 32)
    # Heterogeneous mode (default on when distributed): size each rank's batch to
    # its capacity and rescale its gradient so uneven nodes don't skew the model.
    use_hetero = train_cfg.get("heterogeneous", True) and D.is_distributed()
    plan = None

    if use_hetero:
        capacities = hetero.gather_capacities(hetero.node_capacity(), world)
        plan = hetero.build_plan(capacities, base_batch, len(dataset))
        counts = [plan.steps * b for b in plan.batch_sizes]
        sampler = hetero.ProportionalSampler(len(dataset), counts, rank, shuffle=True)
        batch_size = plan.batch_sizes[rank]
        loss_scale = plan.loss_scales[rank]
        drop_last = True  # counts divide evenly -> exactly plan.steps batches/rank
        metrics.emit({
            "event": "plan",
            "capacities": [round(c) for c in plan.capacities],
            "batch_sizes": plan.batch_sizes,
            "steps": plan.steps,
            "global_batch": plan.global_batch,
        })
    else:
        sampler = (
            DistributedSampler(dataset, num_replicas=world, rank=rank, shuffle=True)
            if D.is_distributed()
            else None
        )
        batch_size = base_batch
        loss_scale = 1.0
        drop_last = False

    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        sampler=sampler,
        shuffle=(sampler is None),
        num_workers=train_cfg.get("num_workers", 0),
        drop_last=drop_last,
    )

    epochs = train_cfg.get("epochs", 1)
    ckpt_every = train_cfg.get("checkpoint_every", 1)
    metrics.emit({
        "event": "start",
        "world_size": world,
        "epochs": epochs,
        "start_epoch": start_epoch,
    })

    for epoch in range(start_epoch, epochs):
        if sampler is not None:
            sampler.set_epoch(epoch)  # reshuffle deterministically across ranks
        model.train()
        running_loss, steps = 0.0, 0
        started = time.time()
        for inputs, targets in loader:
            inputs, targets = inputs.to(device), targets.to(device)
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = loss_fn(outputs, targets)
            # Backward on the (capacity-)scaled loss so DDP's uniform gradient
            # average becomes the batch-size-weighted average; report the raw loss.
            (loss * loss_scale if loss_scale != 1.0 else loss).backward()
            optimizer.step()
            running_loss += loss.item()
            steps += 1

        local_avg = running_loss / max(steps, 1)
        elapsed = time.time() - started
        if use_hetero:
            # Weight the reported loss by this rank's batch, matching aggregation.
            global_avg = metrics.all_reduce_weighted_mean(local_avg, batch_size)
            samples = plan.samples_per_epoch()
        else:
            global_avg = metrics.all_reduce_mean(local_avg)
            samples = steps * batch_size * world
        metrics.emit({
            "event": "epoch",
            "epoch": epoch,
            "loss": round(global_avg, 6),
            "seconds": round(elapsed, 2),
            "samples_per_sec": round(samples / elapsed, 1) if elapsed else 0.0,
        })

        if (epoch + 1) % ckpt_every == 0:
            checkpoint.save(args.checkpoint_dir, model, optimizer, epoch)

    metrics.emit({"event": "done", "epoch": epochs - 1})


def main(argv=None) -> None:
    args = parse_args(argv)
    config = load_config(args.config)
    D.setup(backend=args.backend)
    try:
        run(config, args)
    finally:
        D.cleanup()


if __name__ == "__main__":
    main()
