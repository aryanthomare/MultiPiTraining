"""FastAPI app: serves the dashboard, streams live state, runs actions.

Endpoints
---------
GET  /                 the single-page dashboard
GET  /api/state        cluster inventory + available training configs + run state
POST /api/run          start an orchestrator action (json: action, config, ...)
POST /api/stop         best-effort interrupt of a running train
WS   /ws               live stream: device health, logs, metrics, run status

The active cluster file defaults to ``config/cluster.yaml`` and can be overridden
with the ``MULTIPI_CLUSTER`` environment variable.
"""
from __future__ import annotations

import asyncio
import logging
import os
from pathlib import Path

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from orchestrator.cluster import load_cluster

from .devices import DeviceMonitor
from .events import EventHub
from .runner import RunManager

REPO_ROOT = Path(__file__).resolve().parent.parent
STATIC_DIR = Path(__file__).resolve().parent / "static"
CLUSTER_PATH = os.environ.get("MULTIPI_CLUSTER", str(REPO_ROOT / "config" / "cluster.yaml"))

VALID_ACTIONS = {"provision", "distribute-code", "distribute-data", "train", "fetch-checkpoint"}


def _quiet_paramiko() -> None:
    """Silence paramiko's transport-thread tracebacks for unreachable nodes.

    When a Pi is down, paramiko's background transport thread logs the full
    "Error reading SSH protocol banner" traceback at ERROR level (separate from
    the exception we already catch and surface as an offline device). That spam
    floods the console on every poll, so we raise paramiko's log threshold —
    real failures still show up in the dashboard's per-device ``error`` field.
    """
    logging.getLogger("paramiko").setLevel(logging.CRITICAL)
    logging.getLogger("paramiko.transport").setLevel(logging.CRITICAL)


_quiet_paramiko()


def list_configs() -> list[str]:
    """Repo-relative training config YAMLs (examples + any top-level configs)."""
    found: set[str] = set()
    for path in REPO_ROOT.glob("examples/*.yaml"):
        found.add(path.relative_to(REPO_ROOT).as_posix())
    for path in REPO_ROOT.glob("configs/*.yaml"):
        found.add(path.relative_to(REPO_ROOT).as_posix())
    # Exclude the cluster inventory itself if it ever lands in those dirs.
    return sorted(p for p in found if "cluster" not in Path(p).name)


def create_app() -> FastAPI:
    app = FastAPI(title="MultiPiTraining Dashboard")
    hub = EventHub()
    cluster = load_cluster(CLUSTER_PATH)
    monitor = DeviceMonitor(cluster, hub, interval=float(os.environ.get("MULTIPI_POLL", "5")))
    runner = RunManager(cluster, hub)

    app.state.hub = hub
    app.state.cluster = cluster
    app.state.monitor = monitor
    app.state.runner = runner

    @app.on_event("startup")
    async def _startup() -> None:
        hub.bind_loop(asyncio.get_running_loop())
        monitor.start()

    @app.on_event("shutdown")
    async def _shutdown() -> None:
        monitor.stop()

    @app.get("/api/state")
    async def state() -> JSONResponse:
        return JSONResponse({
            "cluster_path": CLUSTER_PATH,
            "remote_dir": cluster.remote_dir,
            "venv_dir": cluster.venv_dir,
            "master_port": cluster.master_port,
            "world_size": cluster.world_size,
            "nodes": [
                {"host": n.host, "rank": n.node_rank, "user": n.user or cluster.user,
                 "role": "master" if n is cluster.master else "worker"}
                for n in sorted(cluster.nodes, key=lambda x: x.node_rank)
            ],
            "configs": list_configs(),
            "actions": sorted(VALID_ACTIONS),
            "run": hub.run,
        })

    @app.post("/api/run")
    async def run(payload: dict) -> JSONResponse:
        action = payload.get("action")
        if action not in VALID_ACTIONS:
            return JSONResponse({"ok": False, "error": f"invalid action: {action}"}, status_code=400)
        ok, msg = runner.start(
            action,
            config=payload.get("config"),
            checkpoint_dir=payload.get("checkpoint_dir") or "checkpoints",
            data_dir=payload.get("data_dir"),
        )
        return JSONResponse({"ok": ok, "message": msg}, status_code=200 if ok else 409)

    @app.post("/api/stop")
    async def stop() -> JSONResponse:
        ok, msg = runner.stop()
        return JSONResponse({"ok": ok, "message": msg})

    @app.websocket("/ws")
    async def ws(websocket: WebSocket) -> None:
        await websocket.accept()
        queue = hub.subscribe()
        try:
            await websocket.send_json(hub.snapshot())
            while True:
                event = await queue.get()
                await websocket.send_json(event)
        except WebSocketDisconnect:
            pass
        except Exception:
            pass
        finally:
            hub.unsubscribe(queue)

    @app.get("/")
    async def index() -> FileResponse:
        return FileResponse(STATIC_DIR / "index.html")

    if STATIC_DIR.exists():
        app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

    return app


app = create_app()
