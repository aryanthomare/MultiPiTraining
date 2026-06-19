"""Parse the rank-0 ``@METRIC`` stdout protocol and report progress live."""
from __future__ import annotations

import json

METRIC_PREFIX = "@METRIC "


class Monitor:
    """Consumes lines from rank 0's SSH stream and prints training progress."""

    def __init__(self, echo_other: bool = False):
        self.echo_other = echo_other
        self.epochs: list[dict] = []

    def feed(self, line: str) -> None:
        idx = line.find(METRIC_PREFIX)
        if idx == -1:
            if self.echo_other and line.strip():
                print(f"[rank0] {line}")
            return
        try:
            record = json.loads(line[idx + len(METRIC_PREFIX):].strip())
        except json.JSONDecodeError:
            return
        self._handle(record)

    def _handle(self, record: dict) -> None:
        event = record.get("event")
        if event == "start":
            print(
                f"[monitor] started: world_size={record.get('world_size')} "
                f"epochs={record.get('epochs')} resume_from_epoch={record.get('start_epoch')}"
            )
        elif event == "plan":
            caps = record.get("capacities", [])
            gb = [f"{c / 1e9:.1f}GB" for c in caps] if caps and max(caps) > 1e8 else caps
            print(
                f"[monitor] heterogeneous split: capacities={gb} "
                f"batch_sizes={record.get('batch_sizes')} "
                f"steps/epoch={record.get('steps')} global_batch={record.get('global_batch')}"
            )
        elif event == "epoch":
            self.epochs.append(record)
            print(
                f"[monitor] epoch {record['epoch']:>3}  "
                f"loss={record['loss']:.4f}  "
                f"{record['samples_per_sec']:.0f} samp/s  "
                f"({record['seconds']:.1f}s)"
            )
        elif event == "done":
            print(f"[monitor] training complete (through epoch {record.get('epoch')})")
