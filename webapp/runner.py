"""Run orchestrator actions in a background thread and stream their output.

The orchestrator modules report progress with ``print``; we capture that by
redirecting stdout to a writer that publishes each line as a ``log`` event (and
still echoes to the real console). ``train`` additionally gets a Monitor that
emits structured ``metric`` events parsed from rank 0's ``@METRIC`` protocol, so
the browser can chart loss / throughput as epochs complete.

Only one action runs at a time. ``stop`` is best-effort: it kills ``torchrun``
on every node, which unblocks a running ``train``.
"""
from __future__ import annotations

import threading
import time
from contextlib import redirect_stdout
from pathlib import Path
from typing import Optional

from orchestrator import distribute, launch, provision
from orchestrator.cluster import Cluster
from orchestrator.monitor import Monitor

from .events import EventHub

REPO_ROOT = Path(__file__).resolve().parent.parent


class _LineWriter:
    """File-like object: buffers writes, publishes complete lines as log events."""

    def __init__(self, hub: EventHub, real, source: str = "orchestrator"):
        self.hub = hub
        self.real = real
        self.source = source
        self._buf = ""

    def write(self, text: str) -> int:
        if self.real is not None:
            try:
                self.real.write(text)
            except Exception:
                pass
        self._buf += text
        while "\n" in self._buf:
            line, self._buf = self._buf.split("\n", 1)
            self._emit(line)
        return len(text)

    def flush(self) -> None:
        if self._buf:
            self._emit(self._buf)
            self._buf = ""
        if self.real is not None:
            try:
                self.real.flush()
            except Exception:
                pass

    def _emit(self, line: str) -> None:
        if line.strip():
            self.hub.publish({"type": "log", "source": self.source, "line": line, "ts": time.time()})


class _HubMonitor(Monitor):
    """Monitor that also forwards structured records to the hub for charting."""

    def __init__(self, hub: EventHub):
        super().__init__(echo_other=True)  # printed lines are captured by _LineWriter
        self.hub = hub

    def _handle(self, record: dict) -> None:
        super()._handle(record)
        self.hub.publish({"type": "metric", **record, "ts": time.time()})


class RunManager:
    def __init__(self, cluster: Cluster, hub: EventHub):
        self.cluster = cluster
        self.hub = hub
        self._thread: Optional[threading.Thread] = None
        self._lock = threading.Lock()

    @property
    def busy(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def start(self, action: str, config: Optional[str] = None, checkpoint_dir: str = "checkpoints",
              data_dir: Optional[str] = None) -> tuple[bool, str]:
        with self._lock:
            if self.busy:
                return False, "another action is already running"
            self._thread = threading.Thread(
                target=self._run, name=f"action-{action}",
                args=(action, config, checkpoint_dir, data_dir), daemon=True,
            )
            self._thread.start()
            return True, "started"

    def stop(self) -> tuple[bool, str]:
        """Interrupt a running train by killing torchrun on every node.

        Runs in its own thread and deliberately ignores the busy lock — the
        point is to unblock whatever action is currently holding it.
        """
        writer = _LineWriter(self.hub, real=__import__("sys").stdout)

        def _do() -> None:
            with redirect_stdout(writer):
                self._stop_training()
            writer.flush()

        threading.Thread(target=_do, name="action-stop", daemon=True).start()
        return True, "stopping"

    # -- execution --------------------------------------------------------
    def _run(self, action: str, config: Optional[str], checkpoint_dir: str, data_dir: Optional[str]) -> None:
        self._set_run(action, "running", config)
        self.hub.publish({"type": "metrics_reset"})
        writer = _LineWriter(self.hub, real=__import__("sys").stdout)
        status = "done"
        try:
            with redirect_stdout(writer):
                self._dispatch(action, config, checkpoint_dir, data_dir)
        except Exception as exc:  # noqa: BLE001 - report any failure to the UI
            self.hub.publish({"type": "log", "source": "error", "line": f"ERROR: {exc}", "ts": time.time()})
            status = "error"
        finally:
            writer.flush()
        self._set_run(action, status, config, finished=True)

    def _dispatch(self, action: str, config: Optional[str], checkpoint_dir: str, data_dir: Optional[str]) -> None:
        if action == "provision":
            provision.provision(self.cluster, REPO_ROOT)
        elif action == "distribute-code":
            distribute.distribute_code(self.cluster, REPO_ROOT)
        elif action == "distribute-data":
            distribute.distribute_code(self.cluster, REPO_ROOT)
            if data_dir:
                distribute.distribute_data(self.cluster, data_dir)
            else:
                print("[distribute-data] no data dir given; synced code only")
        elif action == "train":
            if not config:
                raise ValueError("train requires a config")
            distribute.distribute_code(self.cluster, REPO_ROOT)
            results = launch.train(
                self.cluster, config, checkpoint_dir=checkpoint_dir, monitor=_HubMonitor(self.hub),
            )
            print(f"[done] per-node exit codes: {dict(sorted(results.items()))}")
            if any(code != 0 for code in results.values()):
                raise RuntimeError("one or more nodes exited non-zero")
        elif action == "fetch-checkpoint":
            master = self.cluster.master
            remote = f"{self.cluster.remote_dir}/{checkpoint_dir}/latest.pt"
            out = REPO_ROOT / "checkpoints" / "latest.pt"
            with self.cluster.connect(master) as conn:
                print(f"fetching {master.host}:{remote} -> {out}")
                conn.get(remote, out)
            print("done")
        elif action == "stop":
            self._stop_training()
        else:
            raise ValueError(f"unknown action: {action}")

    def _stop_training(self) -> None:
        for node in self.cluster.nodes:
            try:
                with self.cluster.connect(node) as conn:
                    conn.run("pkill -f torchrun; pkill -f worker.train")
                print(f"[stop] signalled {node.host}")
            except Exception as exc:  # noqa: BLE001
                print(f"[stop] {node.host}: {exc}")

    def _set_run(self, action: str, status: str, config: Optional[str], finished: bool = False) -> None:
        event = {
            "type": "run",
            "action": action,
            "status": status,
            "config": config,
            "started": None if finished else time.time(),
            "finished": time.time() if finished else None,
        }
        self.hub.publish(event)
