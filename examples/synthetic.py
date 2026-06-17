"""Self-contained example: an MLP on a synthetic classification dataset.

Needs only ``torch`` (no downloads), so it is ideal for the local simulation and
for smoke-testing a freshly provisioned cluster.
"""
from __future__ import annotations

import torch
import torch.nn as nn
from torch.utils.data import TensorDataset

# Fixed projection so train/val share the same labelling rule.
_WEIGHT_SEED = 42


def build_model(in_features: int = 20, hidden: int = 64, num_classes: int = 3) -> nn.Module:
    return nn.Sequential(
        nn.Linear(in_features, hidden),
        nn.ReLU(),
        nn.Linear(hidden, hidden),
        nn.ReLU(),
        nn.Linear(hidden, num_classes),
    )


def build_dataset(
    n_samples: int = 4096,
    in_features: int = 20,
    num_classes: int = 3,
    train: bool = True,
    seed: int = 0,
) -> TensorDataset:
    gen = torch.Generator().manual_seed(seed if train else seed + 1000)
    x = torch.randn(n_samples, in_features, generator=gen)
    weight = torch.randn(
        in_features, num_classes, generator=torch.Generator().manual_seed(_WEIGHT_SEED)
    )
    y = (x @ weight).argmax(dim=1)
    return TensorDataset(x, y)
