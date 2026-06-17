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

from . import checkpoint, distributed as D, metrics, registry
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
    sampler = (
        DistributedSampler(dataset, num_replicas=world, rank=rank, shuffle=True)
        if D.is_distributed()
        else None
    )
    batch_size = train_cfg.get("batch_size", 32)
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        sampler=sampler,
        shuffle=(sampler is None),
        num_workers=train_cfg.get("num_workers", 0),
        drop_last=False,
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
            loss.backward()
            optimizer.step()
            running_loss += loss.item()
            steps += 1

        local_avg = running_loss / max(steps, 1)
        global_avg = metrics.all_reduce_mean(local_avg)
        elapsed = time.time() - started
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
