"""Config-driven construction of the model, dataset, optimizer and loss.

This is what makes the framework accept *any* PyTorch model: a training config
points at a Python module and a factory function, which are imported at runtime
with :mod:`importlib`. To train a new model you write a module exposing
``build_model`` / ``build_dataset`` factories and reference it from YAML — no
edits to the core framework are required.

Config shape (see ``examples/*.yaml``)::

    model:     { module: examples.mnist, factory: build_model, args: {...} }
    dataset:   { module: examples.mnist, factory: build_dataset, args: {...} }
    optimizer: { name: SGD, args: {lr: 0.01} }      # name from torch.optim
    loss:      { name: CrossEntropyLoss }           # name from torch.nn
"""
from __future__ import annotations

import importlib
import inspect
from typing import Any, Iterable

import torch
import torch.nn as nn


def _call_factory(spec: dict, default_factory: str, *args: Any, **extra: Any):
    """Import ``spec['module']`` and call its factory with ``spec['args']``."""
    module = importlib.import_module(spec["module"])
    factory = getattr(module, spec.get("factory", default_factory))
    kwargs = dict(spec.get("args", {}) or {})
    kwargs.update(extra)
    return factory(*args, **kwargs)


def build_model(config: dict) -> nn.Module:
    model = _call_factory(config["model"], "build_model")
    if not isinstance(model, nn.Module):
        raise TypeError("model factory must return a torch.nn.Module")
    return model


def build_dataset(config: dict, train: bool = True):
    """Build a Dataset. If the factory accepts a ``train`` kwarg, it is passed."""
    spec = config["dataset"]
    module = importlib.import_module(spec["module"])
    factory = getattr(module, spec.get("factory", "build_dataset"))
    kwargs = dict(spec.get("args", {}) or {})
    if "train" in inspect.signature(factory).parameters:
        kwargs.setdefault("train", train)
    return factory(**kwargs)


def build_optimizer(config: dict, params: Iterable[torch.nn.Parameter]):
    """Build an optimizer either from ``torch.optim`` by name or a custom factory."""
    spec = config["optimizer"]
    if "module" in spec:
        return _call_factory(spec, "build_optimizer", params)
    cls = getattr(torch.optim, spec["name"])
    return cls(params, **(spec.get("args", {}) or {}))


def build_loss(config: dict) -> nn.Module:
    """Build a loss from ``torch.nn`` by name (defaults to CrossEntropyLoss)."""
    spec = config.get("loss", {"name": "CrossEntropyLoss"})
    if "module" in spec:
        return _call_factory(spec, "build_loss")
    cls = getattr(nn, spec["name"])
    return cls(**(spec.get("args", {}) or {}))
