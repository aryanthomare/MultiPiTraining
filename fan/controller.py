"""Temperature-driven PWM fan controller for the Pi cluster.

One Pi has a fan wired to a GPIO pin through a MOSFET, and that fan blows across
all four Pis. This daemon runs on *that* Pi (started at boot by systemd; see
``fan/multipi-fan.service``). Every tick it collects the CPU temperature of all
four Pis -- its own from the local thermal zone, the other three over SSH
(reusing the same ``config/cluster.yaml`` inventory and paramiko wrapper the
orchestrator already uses) -- and sets the fan's PWM duty cycle from the hottest
reading via :func:`set_fan_pwm`.

The fan blows on every node, so the *hottest* Pi dictates how hard it must run.

Usage on the fan Pi (run from the synced repo root, ``~/multipi``)::

    python -m fan.controller --host 10.0.0.11

Try the curve anywhere -- no GPIO, SSH or cluster needed::

    python -m fan.controller --simulate 55,60,72,48
"""
from __future__ import annotations

import argparse
import os
import signal
import sys
import time
from typing import Dict, Iterable, List, Optional, Sequence

# thermal_zone0 is the SoC sensor on Raspberry Pi OS; value is in millidegrees C.
THERMAL_ZONE = "/sys/class/thermal/thermal_zone0/temp"
REMOTE_TEMP_CMD = f"cat {THERMAL_ZONE}"

# The current duty is written here each tick so the dashboard's SSH poller can
# read it back (webapp/devices.py reads the same path). /run is tmpfs; the
# systemd unit's RuntimeDirectory= creates the parent with the right ownership.
STATUS_FILE = "/run/multipi-fan/duty"


# --- the core mapping -------------------------------------------------------
def duty_for_temps(
    temps: Sequence[Optional[float]],
    *,
    temp_min: float = 50.0,
    temp_max: float = 75.0,
    min_duty: float = 0.25,
) -> float:
    """Map the cluster's hottest CPU temperature to a fan duty cycle in [0, 1].

    Below ``temp_min`` the fan is off; at/above ``temp_max`` it runs full; in
    between the duty ramps linearly from ``min_duty`` to 1.0. ``min_duty`` keeps
    the fan above the duty at which a MOSFET-driven fan stalls (won't spin), so
    it never sits buzzing at, say, 5%.

    ``None`` readings (an offline/unreachable Pi) are ignored. If *no* reading is
    valid we fail safe and run full -- better a loud fan than a cooked Pi.
    """
    valid = [t for t in temps if t is not None]
    if not valid:
        return 1.0
    hottest = max(valid)
    if hottest <= temp_min:
        return 0.0
    if hottest >= temp_max:
        return 1.0
    frac = (hottest - temp_min) / (temp_max - temp_min)
    return min_duty + frac * (1.0 - min_duty)


def set_fan_pwm(temps: Sequence[Optional[float]], fan, **kwargs) -> float:
    """Compute the duty for the four Pi temperatures and apply it to ``fan``.

    ``fan`` is anything with a writable ``value`` in [0, 1] -- a
    :class:`gpiozero.PWMOutputDevice` in production. Keyword args are forwarded
    to :func:`duty_for_temps` (``temp_min``, ``temp_max``, ``min_duty``).
    Returns the duty cycle that was set.
    """
    duty = duty_for_temps(temps, **kwargs)
    fan.value = duty
    return duty


# --- temperature sources ----------------------------------------------------
def read_local_temp(path: str = THERMAL_ZONE) -> Optional[float]:
    """This Pi's CPU temperature in degrees C, or None if unreadable."""
    try:
        with open(path, "r", encoding="utf-8") as fh:
            return int(fh.read().strip()) / 1000.0
    except (OSError, ValueError):
        return None


def _parse_remote_temp(code: int, out: str) -> Optional[float]:
    raw = out.strip()
    if code == 0 and raw.isdigit():
        return int(raw) / 1000.0
    return None


# --- the boot daemon --------------------------------------------------------
class FanController:
    """Polls all four Pis and drives the fan; one SSH session cached per peer.

    Connection handling mirrors ``webapp/devices.py``: a peer that fails to
    answer is reported as ``None`` (ignored by the curve) and its likely-dead
    connection is dropped so we reconnect next tick.
    """

    def __init__(
        self,
        cluster,
        fan_host: str,
        fan,
        *,
        interval: float = 5.0,
        temp_min: float = 50.0,
        temp_max: float = 75.0,
        min_duty: float = 0.25,
        hysteresis: float = 4.0,
        status_path: Optional[str] = STATUS_FILE,
    ):
        self.cluster = cluster
        self.fan_host = fan_host
        self.fan = fan
        self.interval = interval
        self.temp_min = temp_min
        self.temp_max = temp_max
        self.min_duty = min_duty
        self.hysteresis = hysteresis
        self.status_path = status_path
        self._peers = [n for n in cluster.nodes if n.host != fan_host]
        self._conns: Dict[str, object] = {}
        self._fan_on = False
        self._stop = False
        self._status_warned = False
        if self.status_path:
            try:
                os.makedirs(os.path.dirname(self.status_path), exist_ok=True)
            except OSError:
                pass  # surfaced on the first write attempt instead

    def stop(self, *_args) -> None:
        self._stop = True

    def _write_status(self, duty: float) -> None:
        """Publish the current duty (fraction 0..1) for the dashboard to read."""
        if not self.status_path:
            return
        try:
            with open(self.status_path, "w", encoding="utf-8") as fh:
                fh.write(f"{duty:.3f}\n")
        except OSError as exc:
            # Don't fail silently: a missing/unwritable status file is exactly
            # why the dashboard would show no duty. Warn once. The usual cause is
            # running this by hand (non-root can't create /run/multipi-fan) --
            # systemd's RuntimeDirectory= handles that, or pass --status-file.
            if not self._status_warned:
                print(f"[fan] WARNING: cannot write status to {self.status_path}: {exc} "
                      f"-- dashboard won't show duty (run via systemd, or use "
                      f"--status-file in a writable dir)", flush=True)
                self._status_warned = True

    def _remote_temp(self, node) -> Optional[float]:
        try:
            conn = self._conns.get(node.host)
            if conn is None:
                conn = self.cluster.connect(node)
                self._conns[node.host] = conn
            code, out, _ = conn.run(REMOTE_TEMP_CMD)
            return _parse_remote_temp(code, out)
        except Exception:  # noqa: BLE001 - any failure means unreachable this tick
            dead = self._conns.pop(node.host, None)
            if dead is not None:
                try:
                    dead.close()
                except Exception:
                    pass
            return None

    def gather_temps(self) -> Dict[str, Optional[float]]:
        """Temperature of every node, keyed by host (local read for the fan Pi)."""
        temps: Dict[str, Optional[float]] = {self.fan_host: read_local_temp()}
        for node in self._peers:
            temps[node.host] = self._remote_temp(node)
        return temps

    def tick(self) -> tuple[Dict[str, Optional[float]], float]:
        temps = self.gather_temps()
        # Hysteresis: once the fan is running, keep it running until the hottest
        # Pi drops a few degrees below temp_min, so it doesn't click on/off when
        # a node hovers right at the threshold.
        effective_min = self.temp_min - self.hysteresis if self._fan_on else self.temp_min
        duty = set_fan_pwm(
            list(temps.values()),
            self.fan,
            temp_min=effective_min,
            temp_max=self.temp_max,
            min_duty=self.min_duty,
        )
        self._fan_on = duty > 0.0
        self._write_status(duty)
        return temps, duty

    def run(self) -> None:
        while not self._stop:
            temps, duty = self.tick()
            shown = " ".join(
                f"{h}={t:.1f}" if t is not None else f"{h}=--" for h, t in temps.items()
            )
            print(f"[fan] {shown}  -> duty={duty:.0%}", flush=True)
            # Sleep in short slices so SIGTERM stops us promptly at shutdown.
            for _ in range(int(self.interval * 10)):
                if self._stop:
                    break
                time.sleep(0.1)
        self._shutdown()

    def _shutdown(self) -> None:
        # On a clean stop, leave the fan at full as a failsafe rather than off.
        # (Also wire the MOSFET gate so a floating GPIO = fan ON, for crashes.)
        try:
            self.fan.value = 1.0
        except Exception:
            pass
        for conn in self._conns.values():
            try:
                conn.close()
            except Exception:
                pass


class _PrintFan:
    """Stand-in for a real PWM device used by --simulate / when off-Pi."""

    value = 0.0


def _open_fan(pin: int, frequency: int):
    """Create a gpiozero PWM output on ``pin`` (imported lazily; Pi-only)."""
    from gpiozero import PWMOutputDevice  # noqa: PLC0415 - optional, Pi-only dep

    return PWMOutputDevice(pin, frequency=frequency)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="fan.controller", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--cluster", default="config/cluster.yaml", help="cluster inventory YAML")
    p.add_argument("--host", help="host of the Pi running this daemon "
                   "(default: fan.controller_host from the cluster file, else master)")
    p.add_argument("--pin", type=int, default=None,
                   help="BCM GPIO pin driving the MOSFET gate (default: fan.pwm_pin from cluster file)")
    p.add_argument("--frequency", type=int, default=100, help="PWM frequency in Hz")
    p.add_argument("--status-file", default=STATUS_FILE,
                   help="file the current duty is written to for the dashboard")
    p.add_argument("--interval", type=float, default=5.0, help="seconds between polls")
    p.add_argument("--temp-min", type=float, default=50.0, help="deg C: fan off below this")
    p.add_argument("--temp-max", type=float, default=75.0, help="deg C: fan full at/above this")
    p.add_argument("--min-duty", type=float, default=0.25, help="lowest non-zero duty (anti-stall)")
    p.add_argument("--hysteresis", type=float, default=4.0, help="deg C of on/off hysteresis")
    p.add_argument("--simulate", metavar="T1,T2,T3,T4",
                   help="print the duty for these comma-separated temps and exit (no GPIO/SSH)")
    return p


def main(argv: Optional[Iterable[str]] = None) -> None:
    args = build_parser().parse_args(list(argv) if argv is not None else None)

    if args.simulate:
        temps: List[Optional[float]] = [float(x) for x in args.simulate.split(",")]
        duty = duty_for_temps(temps, temp_min=args.temp_min, temp_max=args.temp_max,
                              min_duty=args.min_duty)
        print(f"temps={temps}  -> duty={duty:.0%}")
        return

    # Imported here so --simulate works without paramiko/PyYAML installed.
    from orchestrator.cluster import load_cluster  # noqa: PLC0415

    cluster = load_cluster(args.cluster)
    fan_host = args.host or cluster.fan_host or cluster.master.host
    if fan_host not in {n.host for n in cluster.nodes}:
        sys.exit(f"fan host {fan_host} is not a node in {args.cluster}")
    pin = args.pin if args.pin is not None else cluster.fan_pin

    fan = _open_fan(pin, args.frequency)
    controller = FanController(
        cluster, fan_host, fan,
        interval=args.interval,
        temp_min=args.temp_min,
        temp_max=args.temp_max,
        min_duty=args.min_duty,
        hysteresis=args.hysteresis,
        status_path=args.status_file,
    )
    # systemd stops the service with SIGTERM; handle it (and Ctrl-C) cleanly.
    signal.signal(signal.SIGTERM, controller.stop)
    signal.signal(signal.SIGINT, controller.stop)
    print(f"[fan] controlling GPIO{pin} on {fan_host}; "
          f"{args.temp_min:.0f}-{args.temp_max:.0f}C, min duty {args.min_duty:.0%}", flush=True)
    controller.run()


if __name__ == "__main__":
    main()
