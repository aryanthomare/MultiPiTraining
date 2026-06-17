"""Worker package — runs on each Raspberry Pi under torchrun.

Contains the DDP training loop and supporting utilities. This package must be
importable on the Pis with only the dependencies in ``requirements-worker.txt``
(torch, torchvision, PyYAML) — it must NOT import anything from ``orchestrator``.
"""
