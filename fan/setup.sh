#!/usr/bin/env bash
# Make THIS Pi able to run the fan controller (fan/controller.py).
#
# Any node can be the fan controller -- it just needs the GPIO + SSH deps in its
# worker venv. lgpio has no prebuilt wheel for newer Pythons on piwheels, so pip
# compiles it from source, which needs swig + Python headers + the lgpio C lib.
# This installs those, then the venv deps. Run it ON the Pi:
#
#     bash ~/multipi/fan/setup.sh
#
# (Re-runnable; apt + pip both no-op when everything is already present.)
set -euo pipefail

VENV="${VENV:-$HOME/multipi-venv}"
REQS="${REQS:-$HOME/multipi/requirements-fan.txt}"

echo "[fan-setup] installing build prerequisites (sudo) ..."
sudo apt-get update
sudo apt-get install -y swig python3-dev liblgpio-dev

echo "[fan-setup] installing venv deps from $REQS ..."
"$VENV/bin/pip" install -r "$REQS"

echo "[fan-setup] verifying imports ..."
"$VENV/bin/python" -c "import gpiozero, lgpio, paramiko; print('[fan-setup] OK')"
