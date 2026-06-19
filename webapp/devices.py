"""Background poller that reports live health for every node in the cluster.

For each node it opens (and caches) an SSH session and runs a single combined
command that prints CPU temperature, load average, memory and uptime. Results
are pushed to the :class:`EventHub` as ``device`` events. A node that fails to
connect or respond is reported ``offline`` instead of dropping off the page.
"""
from __future__ import annotations

import threading
import time
from typing import Dict, Optional

from orchestrator.cluster import Cluster, Node
from orchestrator.ssh import PiConnection

from .events import EventHub

# One round-trip per node: emit KEY=VALUE lines we can parse without a shell on
# our side. Each piece guards against missing files so the command never errors.
PROBE = (
    'echo "TEMP=$(cat /sys/class/thermal/thermal_zone0/temp 2>/dev/null)"; '
    'echo "LOAD=$(cut -d\\  -f1-3 /proc/loadavg 2>/dev/null)"; '
    'echo "UPTIME=$(cut -d\\  -f1 /proc/uptime 2>/dev/null)"; '
    'echo "MEM=$(free -b 2>/dev/null | awk \'/^Mem:/{print $2\" \"$3}\')"; '
    'echo "CPUS=$(nproc 2>/dev/null)"; '
    'echo "FAN=$(cat /run/multipi-fan/duty 2>/dev/null)"; '
    'echo "HOSTNAME=$(hostname 2>/dev/null)"'
)


class DeviceMonitor:
    def __init__(self, cluster: Cluster, hub: EventHub, interval: float = 5.0):
        self.cluster = cluster
        self.hub = hub
        self.interval = interval
        self._conns: Dict[str, Optional[PiConnection]] = {}
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None

    def start(self) -> None:
        self._thread = threading.Thread(target=self._loop, name="device-monitor", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        for conn in self._conns.values():
            if conn is not None:
                try:
                    conn.close()
                except Exception:
                    pass

    def _loop(self) -> None:
        while not self._stop.is_set():
            threads = [
                threading.Thread(target=self._poll_node, args=(node,), daemon=True)
                for node in self.cluster.nodes
            ]
            for t in threads:
                t.start()
            for t in threads:
                t.join()
            self._stop.wait(self.interval)

    def _connection(self, node: Node) -> PiConnection:
        conn = self._conns.get(node.host)
        if conn is None:
            conn = self.cluster.connect(node)
            self._conns[node.host] = conn
        return conn

    def _poll_node(self, node: Node) -> None:
        try:
            conn = self._connection(node)
            code, out, _ = conn.run(PROBE)
            if code != 0:
                raise RuntimeError(f"probe exited {code}")
            self.hub.publish(self._parse(node, out))
        except Exception as exc:  # noqa: BLE001 - any failure means unreachable
            # Drop the cached (likely dead) connection so we reconnect next tick.
            old = self._conns.pop(node.host, None)
            if old is not None:
                try:
                    old.close()
                except Exception:
                    pass
            self.hub.publish(self._offline(node, str(exc)))

    def _parse(self, node: Node, out: str) -> dict:
        fields: Dict[str, str] = {}
        for line in out.splitlines():
            if "=" in line:
                key, _, value = line.partition("=")
                fields[key.strip()] = value.strip()

        temp_c = None
        raw_temp = fields.get("TEMP", "")
        if raw_temp.isdigit():
            temp_c = round(int(raw_temp) / 1000.0, 1)

        load = None
        load_parts = fields.get("LOAD", "").split()
        if load_parts:
            try:
                load = [float(x) for x in load_parts]
            except ValueError:
                load = None

        uptime_s = None
        try:
            uptime_s = float(fields.get("UPTIME", ""))
        except ValueError:
            pass

        mem_total = mem_used = None
        mem_parts = fields.get("MEM", "").split()
        if len(mem_parts) == 2:
            try:
                mem_total, mem_used = int(mem_parts[0]), int(mem_parts[1])
            except ValueError:
                pass

        cpus = None
        if fields.get("CPUS", "").isdigit():
            cpus = int(fields["CPUS"])

        # Only the fan-controller node has the duty file; others report nothing.
        fan_duty = None
        try:
            fan_duty = round(float(fields.get("FAN", "")), 3)
        except ValueError:
            pass

        return {
            "type": "device",
            "host": node.host,
            "rank": node.node_rank,
            "user": node.user or self.cluster.user,
            "role": "master" if node is self.cluster.master else "worker",
            "online": True,
            "temp_c": temp_c,
            "load": load,
            "uptime_s": uptime_s,
            "mem_total": mem_total,
            "mem_used": mem_used,
            "cpus": cpus,
            "fan_duty": fan_duty,
            "hostname": fields.get("HOSTNAME") or None,
            "error": None,
            "ts": time.time(),
        }

    def _offline(self, node: Node, error: str) -> dict:
        return {
            "type": "device",
            "host": node.host,
            "rank": node.node_rank,
            "user": node.user or self.cluster.user,
            "role": "master" if node is self.cluster.master else "worker",
            "online": False,
            "temp_c": None,
            "load": None,
            "uptime_s": None,
            "mem_total": None,
            "mem_used": None,
            "cpus": None,
            "fan_duty": None,
            "hostname": None,
            "error": error,
            "ts": time.time(),
        }
