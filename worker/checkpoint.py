"""Checkpoint save / resume.

Only rank 0 writes checkpoints (to its own local disk on the master Pi). On
resume, rank 0 reads the latest checkpoint and broadcasts the whole payload to
every rank via ``broadcast_object_list`` (gloo supports this for arbitrary
picklable objects), so all ranks restore identical model + optimizer state even
though only the master holds the file.
"""
from __future__ import annotations

import glob
import os
from typing import Optional

import torch
import torch.distributed as dist

from .distributed import is_distributed, is_master


def _epoch_path(ckpt_dir: str, epoch: int) -> str:
    return os.path.join(ckpt_dir, f"checkpoint_epoch{epoch:04d}.pt")


def _latest_path(ckpt_dir: str) -> str:
    return os.path.join(ckpt_dir, "latest.pt")


def _atomic_save(payload: dict, path: str) -> None:
    tmp = path + ".tmp"
    torch.save(payload, tmp)
    os.replace(tmp, path)


def save(ckpt_dir: str, model, optimizer, epoch: int, extra: Optional[dict] = None) -> None:
    """Persist model+optimizer+epoch. No-op on non-master ranks."""
    if not is_master():
        return
    os.makedirs(ckpt_dir, exist_ok=True)
    raw = model.module if hasattr(model, "module") else model
    payload = {
        "model": raw.state_dict(),
        "optimizer": optimizer.state_dict(),
        "epoch": epoch,
    }
    if extra:
        payload.update(extra)
    _atomic_save(payload, _epoch_path(ckpt_dir, epoch))
    _atomic_save(payload, _latest_path(ckpt_dir))


def _find_latest(ckpt_dir: str) -> Optional[str]:
    latest = _latest_path(ckpt_dir)
    if os.path.exists(latest):
        return latest
    matches = glob.glob(os.path.join(ckpt_dir, "checkpoint_epoch*.pt"))
    return max(matches, key=os.path.getmtime) if matches else None


def load(ckpt_dir: str, model, optimizer, device: str = "cpu") -> int:
    """Resume from the latest checkpoint if one exists.

    Rank 0 reads the file and broadcasts it to all ranks. Returns the epoch to
    start from (0 when there is nothing to resume).
    """
    payload = None
    if is_master():
        path = _find_latest(ckpt_dir)
        if path is not None:
            payload = torch.load(path, map_location=device)

    if is_distributed():
        holder = [payload]
        dist.broadcast_object_list(holder, src=0)
        payload = holder[0]

    if payload is None:
        return 0

    raw = model.module if hasattr(model, "module") else model
    raw.load_state_dict(payload["model"])
    if optimizer is not None and payload.get("optimizer") is not None:
        optimizer.load_state_dict(payload["optimizer"])
    return int(payload.get("epoch", 0)) + 1
