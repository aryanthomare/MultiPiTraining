"""Bootstrap each Pi: check arch, create venv, sync code, install worker deps.

Idempotent — safe to re-run. Requires 64-bit Raspberry Pi OS (aarch64); the
PyTorch wheels do not install on 32-bit OS. Progress is reported step-by-step,
and the (slow) pip install streams its output live so you can see what it's
doing instead of staring at a silent terminal for minutes.
"""
from __future__ import annotations

from .cluster import SYNC_EXCLUDE, Cluster

WORKER_REQS = "requirements-worker.txt"


def provision(cluster: Cluster, repo_root) -> None:
    nodes = sorted(cluster.nodes, key=lambda n: n.node_rank)
    total = len(nodes)
    failures = []

    for index, node in enumerate(nodes, start=1):
        role = "master" if node is cluster.master else "worker"
        print(f"\n[{index}/{total}] === {node.host} (rank {node.node_rank}, {role}) ===")
        try:
            with cluster.connect(node) as conn:
                print("  [1/5] checking architecture ...")
                _, out, _ = conn.run("uname -m")
                arch = out.strip()
                print(f"        arch = {arch}")
                if arch not in ("aarch64", "arm64"):
                    print(f"        WARNING: expected 64-bit aarch64; torch wheels may fail on '{arch}'.")

                print(f"  [2/5] creating venv at {cluster.venv_dir} ...")
                conn.run(f"python3 -m venv {cluster.venv_dir}")

                print(f"  [3/5] syncing code -> {cluster.remote_dir} ...")
                count = conn.put_dir(repo_root, cluster.remote_dir, exclude=SYNC_EXCLUDE)
                print(f"        uploaded {count} files")

                pip = f"{cluster.venv_dir}/bin/pip"
                print("  [4/5] upgrading pip ...")
                conn.run(f"{pip} install --upgrade pip")

                # pip buffers wheel downloads in $TMPDIR, which on Raspberry Pi OS
                # is a small RAM-backed tmpfs (/tmp, often <1 GB). The large ARM
                # torch wheels overflow it ("No space left on device") even when
                # the SD card has gigabytes free. Redirect TMPDIR to the on-disk
                # remote dir and disable the HTTP cache that buffers responses.
                piptmp = f"{cluster.remote_dir}/.pip-tmp"
                conn.run(f"mkdir -p {piptmp}")
                print("  [5/5] installing worker requirements "
                      "(torch is ~100s of MB; first run takes minutes — live output below):")
                cmd = (
                    f"TMPDIR={piptmp} {pip} install --no-cache-dir --progress-bar off "
                    f"-r {cluster.remote_dir}/{WORKER_REQS}"
                )
                code = conn.run_stream(cmd, lambda line: _echo(line))
                if code != 0:
                    print(f"  pip install FAILED (exit {code}) — see streamed output above")
                    failures.append(node.host)
                    continue

                py = f"{cluster.venv_dir}/bin/python"
                _, out, err = conn.run(f"{py} -c \"import torch; print(torch.__version__)\"")
                print(f"        torch version: {(out or err).strip()}")
            print(f"  [{index}/{total}] {node.host} done OK")
        except Exception as exc:  # noqa: BLE001 - surface per-node failures, keep going
            print(f"  [{index}/{total}] {node.host} FAILED: {exc}")
            failures.append(node.host)

    print(f"\n[provision] complete: {total - len(failures)}/{total} nodes OK", end="")
    print(f"; failed: {', '.join(failures)}" if failures else " (all nodes provisioned)")


def _echo(line: str) -> None:
    """Print a streamed remote line, indented under the current step."""
    if line.strip():
        print(f"        | {line}")
