"""Tiny YAML config loader shared by the worker modules."""
from __future__ import annotations

import yaml


def load_config(path: str) -> dict:
    """Load a training config YAML into a plain dict."""
    with open(path, "r", encoding="utf-8") as fh:
        return yaml.safe_load(fh)
