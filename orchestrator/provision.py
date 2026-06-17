"""Bootstrap each Pi: check arch, create venv, sync code, install worker deps.

Idempotent — safe to re-run. Requires 64-bit Raspberry Pi OS (aarch64); the
PyTorch wheels do not install on 32-bit OS.
"""
from __future__ import annotations

from .cluster import SYNC_EXCLUDE, Cluster

WORKER_REQS = "requirements-worker.txt"


def provision(cluster: Cluster, repo_root) -> None:
    for node in sorted(cluster.nodes, key=lambda n: n.node_rank):
        role = "master" if node is cluster.master else "worker"
        print(f"[provision] {node.host} (rank {node.node_rank}, {role})")
        with cluster.connect(node) as conn:
            code, out, _ = conn.run("uname -m")
            arch = out.strip()
            print(f"  arch = {arch}")
            if arch not in ("aarch64", "arm64"):
                print(f"  WARNING: expected 64-bit aarch64; PyTorch wheels may fail on '{arch}'.")

            print(f"  creating venv at {cluster.venv_dir}")
            conn.run(f"python3 -m venv {cluster.venv_dir}")

            print(f"  syncing code -> {cluster.remote_dir}")
            n = conn.put_dir(repo_root, cluster.remote_dir, exclude=SYNC_EXCLUDE)
            print(f"  uploaded {n} files")

            pip = f"{cluster.venv_dir}/bin/pip"
            conn.run(f"{pip} install --upgrade pip")
            print("  installing worker requirements (slow on a Pi the first time)...")
            code, out, err = conn.run(f"{pip} install -r {cluster.remote_dir}/{WORKER_REQS}")
            if code != 0:
                print(f"  pip install FAILED:\n{err or out}")
                continue

            py = f"{cluster.venv_dir}/bin/python"
            code, out, err = conn.run(f"{py} -c \"import torch; print(torch.__version__)\"")
            print(f"  torch version: {(out or err).strip()}")
        print(f"[provision] {node.host} done")
