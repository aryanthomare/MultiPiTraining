"""Orchestrator package — runs on the Windows control PC.

Drives the Raspberry Pi cluster over SSH (paramiko): provisioning, code/data
sync, launching torchrun on every node, and tailing rank-0 metrics. It never
joins the process group. Depends only on ``requirements-orchestrator.txt``
(paramiko, PyYAML) and must NOT import anything from ``worker``.
"""
