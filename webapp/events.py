"""A tiny thread-safe pub/sub hub bridging worker threads to async WebSockets.

Background threads (the device poller, the action runner) call :meth:`publish`
from outside the event loop; subscribers (WebSocket handlers) await an
``asyncio.Queue``. ``publish`` hops onto the loop via ``call_soon_threadsafe``
so it is safe to call from any thread.

The hub also keeps a small ``snapshot`` of the latest known state (per-device
health, current run status, recent metrics and log lines) so a freshly
connected browser can render immediately instead of waiting for the next tick.
"""
from __future__ import annotations

import asyncio
from collections import deque
from threading import Lock
from typing import Any, Deque, Dict, Set


class EventHub:
    def __init__(self, log_history: int = 400, metric_history: int = 200, device_history: int = 360):
        self._loop: asyncio.AbstractEventLoop | None = None
        self._subscribers: Set[asyncio.Queue] = set()
        self._lock = Lock()
        # Latest-known state for replay to new subscribers.
        self.devices: Dict[str, dict] = {}
        self.run: dict = {"action": None, "status": "idle", "config": None, "started": None, "finished": None}
        self._logs: Deque[dict] = deque(maxlen=log_history)
        self._metrics: Deque[dict] = deque(maxlen=metric_history)
        # Per-host rolling time series for the temperature / load charts. At the
        # default 5s poll, 360 samples is ~30 min of trend kept for new clients.
        self._device_history_len = device_history
        self._device_history: Dict[str, Deque[dict]] = {}

    def bind_loop(self, loop: asyncio.AbstractEventLoop) -> None:
        self._loop = loop

    # -- subscription (async side) ----------------------------------------
    def subscribe(self) -> asyncio.Queue:
        q: asyncio.Queue = asyncio.Queue(maxsize=1000)
        with self._lock:
            self._subscribers.add(q)
        return q

    def unsubscribe(self, q: asyncio.Queue) -> None:
        with self._lock:
            self._subscribers.discard(q)

    def snapshot(self) -> dict:
        with self._lock:
            return {
                "type": "snapshot",
                "devices": list(self.devices.values()),
                "run": dict(self.run),
                "logs": list(self._logs),
                "metrics": list(self._metrics),
                "device_history": {h: list(dq) for h, dq in self._device_history.items()},
            }

    # -- publishing (thread side) -----------------------------------------
    def publish(self, event: Dict[str, Any]) -> None:
        """Record into the snapshot and fan out to all subscribers (any thread)."""
        self._record(event)
        if self._loop is None:
            return
        self._loop.call_soon_threadsafe(self._fanout, event)

    def _record(self, event: Dict[str, Any]) -> None:
        etype = event.get("type")
        with self._lock:
            if etype == "device":
                self.devices[event["host"]] = event
                dq = self._device_history.get(event["host"])
                if dq is None:
                    dq = deque(maxlen=self._device_history_len)
                    self._device_history[event["host"]] = dq
                load = event.get("load")
                dq.append({
                    "ts": event.get("ts"),
                    "temp_c": event.get("temp_c"),
                    "load": load[0] if load else None,
                    "fan_duty": event.get("fan_duty"),
                })
            elif etype == "run":
                self.run = {k: v for k, v in event.items() if k != "type"}
            elif etype == "log":
                self._logs.append(event)
            elif etype == "metric":
                self._metrics.append(event)
            elif etype == "metrics_reset":
                self._metrics.clear()

    def _fanout(self, event: Dict[str, Any]) -> None:
        with self._lock:
            subscribers = list(self._subscribers)
        for q in subscribers:
            try:
                q.put_nowait(event)
            except asyncio.QueueFull:
                pass
