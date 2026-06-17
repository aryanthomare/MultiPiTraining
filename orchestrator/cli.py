"""Command-line entrypoint for the orchestrator.

Usage (from the repo root on the Windows PC)::

    python -m orchestrator.cli provision
    python -m orchestrator.cli distribute-data --data-dir ./data
    python -m orchestrator.cli train --config examples/mnist.yaml
    python -m orchestrator.cli fetch-checkpoint --out checkpoints/latest.pt
"""
from __future__ import annotations

import argparse
from pathlib import Path

from . import distribute, launch, provision
from .cluster import load_cluster
from .monitor import Monitor

REPO_ROOT = Path(__file__).resolve().parent.parent


def cmd_provision(args) -> None:
    cluster = load_cluster(args.cluster)
    provision.provision(cluster, REPO_ROOT)


def cmd_distribute_data(args) -> None:
    cluster = load_cluster(args.cluster)
    distribute.distribute_code(cluster, REPO_ROOT)
    if args.data_dir:
        distribute.distribute_data(cluster, args.data_dir)


def cmd_train(args) -> None:
    cluster = load_cluster(args.cluster)
    if not args.no_sync:
        distribute.distribute_code(cluster, REPO_ROOT)
    monitor = Monitor(echo_other=args.verbose)
    results = launch.train(
        cluster,
        args.config,
        checkpoint_dir=args.checkpoint_dir,
        monitor=monitor,
    )
    print(f"[done] per-node exit codes: {dict(sorted(results.items()))}")
    if any(code != 0 for code in results.values()):
        raise SystemExit(1)


def cmd_fetch_checkpoint(args) -> None:
    cluster = load_cluster(args.cluster)
    master = cluster.master
    remote = f"{cluster.remote_dir}/{args.checkpoint_dir}/latest.pt"
    out = Path(args.out)
    with cluster.connect(master) as conn:
        print(f"fetching {master.host}:{remote} -> {out}")
        conn.get(remote, out)
    print("done")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="multipi")
    parser.add_argument("--cluster", default="config/cluster.yaml", help="cluster inventory YAML")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("provision", help="bootstrap venv + deps + code on every Pi")
    p.set_defaults(func=cmd_provision)

    p = sub.add_parser("distribute-data", help="sync code (and optionally a dataset) to every Pi")
    p.add_argument("--data-dir", default=None, help="local dataset dir to copy to each Pi")
    p.set_defaults(func=cmd_distribute_data)

    p = sub.add_parser("train", help="launch distributed training across the cluster")
    p.add_argument("--config", required=True, help="training config YAML (repo-relative path)")
    p.add_argument("--checkpoint-dir", default="checkpoints")
    p.add_argument("--no-sync", action="store_true", help="skip syncing code before launching")
    p.add_argument("--verbose", action="store_true", help="echo rank-0 non-metric output")
    p.set_defaults(func=cmd_train)

    p = sub.add_parser("fetch-checkpoint", help="pull the latest checkpoint from the master Pi")
    p.add_argument("--checkpoint-dir", default="checkpoints")
    p.add_argument("--out", default="checkpoints/latest.pt")
    p.set_defaults(func=cmd_fetch_checkpoint)

    return parser


def main(argv=None) -> None:
    args = build_parser().parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
