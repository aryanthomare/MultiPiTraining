"""Cluster inventory model loaded from ``config/cluster.yaml``."""
from __future__ import annotations

import os
from dataclasses import dataclass
from typing import List

from .config import load_yaml
from .ssh import PiConnection

# Path components never synced to the Pis.
SYNC_EXCLUDE = {".git", "__pycache__", ".venv", "venv", "data", "checkpoints", ".pytest_cache"}


@dataclass
class Node:
    host: str
    node_rank: int
    user: str | None = None  # overrides the cluster-wide ssh.user (e.g. rpi0 on rpi0.local)


@dataclass
class Cluster:
    nodes: List[Node]
    user: str | None = None
    key_filename: str | None = None
    password: str | None = None
    port: int = 22
    # Home-relative so they resolve correctly even when each Pi has a different
    # login user / home dir; '~' is expanded per-connection for SFTP.
    remote_dir: str = "~/multipi"
    venv_dir: str = "~/multipi-venv"
    master_port: int = 29500
    # Fan control: the node that drives the PWM fan and which GPIO pin it uses.
    # ``fan_host`` is None when no fan is configured (falls back to the master).
    fan_host: str | None = None
    fan_pin: int = 18

    @property
    def master(self) -> Node:
        """The node with the lowest node_rank acts as the rendezvous master."""
        return min(self.nodes, key=lambda n: n.node_rank)

    @property
    def world_size(self) -> int:
        return len(self.nodes)

    def connect(self, node: Node) -> PiConnection:
        key = os.path.expanduser(self.key_filename) if self.key_filename else None
        user = node.user or self.user
        if not user:
            raise ValueError(
                f"no SSH user for {node.host}: set a per-node 'user' or a cluster-wide 'ssh.user'"
            )
        return PiConnection(
            node.host,
            user,
            key_filename=key,
            password=self.password,
            port=self.port,
        )


def load_cluster(path: str) -> Cluster:
    data = load_yaml(path)
    ssh = data.get("ssh", {}) or {}
    fan = data.get("fan", {}) or {}
    nodes = [
        Node(host=n["host"], node_rank=int(n["node_rank"]), user=n.get("user"))
        for n in data["nodes"]
    ]
    return Cluster(
        nodes=nodes,
        user=ssh.get("user"),
        key_filename=ssh.get("key_filename"),
        password=ssh.get("password"),
        port=int(ssh.get("port", 22)),
        remote_dir=data.get("remote_dir", "~/multipi"),
        venv_dir=data.get("venv_dir", "~/multipi-venv"),
        master_port=int(data.get("master_port", 29500)),
        fan_host=fan.get("controller_host"),
        fan_pin=int(fan.get("pwm_pin", 18)),
    )
