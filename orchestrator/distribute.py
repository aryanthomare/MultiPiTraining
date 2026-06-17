"""Push framework code and datasets out to every Pi over SFTP."""
from __future__ import annotations

from .cluster import SYNC_EXCLUDE, Cluster


def distribute_code(cluster: Cluster, repo_root) -> None:
    """Sync the framework source to every node (excludes data/checkpoints)."""
    for node in cluster.nodes:
        with cluster.connect(node) as conn:
            n = conn.put_dir(repo_root, cluster.remote_dir, exclude=SYNC_EXCLUDE)
            print(f"[sync] code -> {node.host}:{cluster.remote_dir} ({n} files)")


def distribute_data(cluster: Cluster, local_data_dir, remote_subdir: str = "data") -> None:
    """Copy a local dataset directory to ``<remote_dir>/<remote_subdir>`` on each Pi.

    Each Pi receives a full copy; ``DistributedSampler`` then ensures every rank
    iterates only its own shard of the samples at training time.
    """
    for node in cluster.nodes:
        remote = f"{cluster.remote_dir}/{remote_subdir}"
        with cluster.connect(node) as conn:
            n = conn.put_dir(local_data_dir, remote)
            print(f"[sync] data -> {node.host}:{remote} ({n} files)")
