"""Launch torchrun on every Pi concurrently and route output.

Rank 0's stream is fed to the :class:`Monitor`; other ranks' lines are printed
with a prefix (mostly torchrun logs / tracebacks if something goes wrong).
"""
from __future__ import annotations

import threading
from typing import Dict, Optional

from .cluster import Cluster, Node
from .monitor import Monitor


def build_torchrun_cmd(cluster: Cluster, node: Node, config_rel: str, checkpoint_dir: str) -> str:
    master = cluster.master
    torchrun = f"{cluster.venv_dir}/bin/torchrun"
    return (
        f"cd {cluster.remote_dir} && "
        f"OMP_NUM_THREADS=4 {torchrun} "
        f"--nnodes={cluster.world_size} "
        f"--nproc_per_node=1 "
        f"--node_rank={node.node_rank} "
        f"--master_addr={master.host} "
        f"--master_port={cluster.master_port} "
        f"-m worker.train "
        f"--config {config_rel} "
        f"--checkpoint-dir {checkpoint_dir}"
    )


def train(
    cluster: Cluster,
    config_rel: str,
    checkpoint_dir: str = "checkpoints",
    monitor: Optional[Monitor] = None,
) -> Dict[int, int]:
    """Start training on all nodes, block until all finish, return exit codes."""
    results: Dict[int, int] = {}
    threads = []

    def run_node(node: Node) -> None:
        cmd = build_torchrun_cmd(cluster, node, config_rel, checkpoint_dir)
        is_master = node is cluster.master

        def on_line(line: str) -> None:
            if is_master and monitor is not None:
                monitor.feed(line)
            elif line.strip():
                print(f"[rank{node.node_rank}] {line}")

        try:
            with cluster.connect(node) as conn:
                results[node.node_rank] = conn.run_stream(cmd, on_line)
        except Exception as exc:  # noqa: BLE001 - surface per-node failures
            print(f"[rank{node.node_rank}] connection/exec error: {exc}")
            results[node.node_rank] = -1

    for node in cluster.nodes:
        thread = threading.Thread(target=run_node, args=(node,), daemon=True)
        thread.start()
        threads.append(thread)
    for thread in threads:
        thread.join()
    return results
