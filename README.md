# MultiPiTraining

Distribute PyTorch training across **4 Raspberry Pi 4s** on a LAN, orchestrated
from a **Windows PC**. Training uses **data-parallel DDP** (`torch.distributed`)
over the **gloo** backend (CPU/ARM-friendly). The Windows PC is **orchestrator
only** — it provisions the Pis, syncs code/data, launches `torchrun` on each
node, and tails metrics; it never computes gradients.

Any PyTorch model works: point a small YAML config at a module that exposes
`build_model` / `build_dataset` factories. No core code changes required.

## Architecture

```
Windows PC (orchestrator)            4x Raspberry Pi 4  (gloo all-reduce ring)
  orchestrator.cli  --SSH/paramiko-->  Pi0 (rank0/master)  torchrun -m worker.train
    provision                          Pi1 (rank1)         torchrun -m worker.train
    distribute-data                    Pi2 (rank2)         torchrun -m worker.train
    train  (tails rank0 @METRIC)       Pi3 (rank3)         torchrun -m worker.train
    fetch-checkpoint
```

- `WORLD_SIZE = 4`, one process per Pi, `OMP_NUM_THREADS=4` to use all cores.
- `MASTER_ADDR` = Pi 0's IP, `MASTER_PORT = 29500` (static torchrun rendezvous).

## Layout

| Path | Runs on | Purpose |
|------|---------|---------|
| `orchestrator/` | Windows | SSH driver: provision, sync, launch, monitor, fetch |
| `worker/` | each Pi | DDP training loop, config registry, checkpoint, metrics |
| `examples/` | both | `synthetic` (no deps) and `mnist` model/dataset factories + YAML |
| `tools/local_sim.py` | Windows | Run N gloo workers locally to test without hardware |
| `webapp/` | Windows | Web dashboard: live device health + run orchestrator actions |
| `config/cluster.yaml` | Windows | Pi inventory (hosts, SSH creds, paths) |

## Prerequisites

- **Pis:** 64-bit Raspberry Pi OS (required — aarch64 PyTorch wheels do not run
  on 32-bit), Python 3, SSH enabled, on the same LAN. Reachable by IP or by
  mDNS `.local` hostname (e.g. `rpi0@rpi0.local`) — the default inventory uses
  the latter, with each Pi logging in as its own user (`rpi0`..`rpi3`).
- **Windows PC:** Python 3.9+, key-based SSH access to each Pi.

## 1. Set up the control PC

```powershell
pip install -r requirements-orchestrator.txt
# torch is only needed locally if you want to run the local simulation:
pip install torch
```

## 2. Smoke-test locally (no Pis)

```powershell
python tools/local_sim.py --nproc 4 --config examples/synthetic.yaml
```

This spawns 4 gloo processes and runs the full DDP path. You should see the loss
fall across epochs and `checkpoints/local_sim/latest.pt` appear.

## 3. Configure the cluster

Edit `config/cluster.yaml` with your Pis' IPs and SSH credentials. Node
`node_rank: 0` is the master.

## 4. Provision the Pis

```powershell
python -m orchestrator.cli provision
```

Creates a venv on each Pi, syncs the code, and installs `requirements-worker.txt`
(first run is slow — PyTorch wheels on a Pi). Verifies `import torch` per node.

## 5. Train

```powershell
# synthetic (no dataset needed):
python -m orchestrator.cli train --config examples/synthetic.yaml

# MNIST (each Pi downloads its own copy with download:true):
python -m orchestrator.cli train --config examples/mnist.yaml
```

To distribute a local dataset instead of downloading per-Pi:

```powershell
python -m orchestrator.cli distribute-data --data-dir ./data
```

The orchestrator streams rank 0's aggregated `loss` / `samples_per_sec` per epoch.

## 6. Checkpoint / resume

Rank 0 writes `checkpoints/` on the master Pi every `checkpoint_every` epochs.
Re-running `train` auto-resumes from the latest checkpoint. Pull it back with:

```powershell
python -m orchestrator.cli fetch-checkpoint --out checkpoints/latest.pt
```

## Web dashboard

A browser dashboard that monitors every device in the active `config/cluster.yaml`
and drives the orchestrator with a live view of what's happening.

```powershell
pip install -r requirements-web.txt   # fastapi + uvicorn (plus the orchestrator reqs)
python -m webapp                       # serves http://127.0.0.1:8000
```

What it gives you:

- **Live device monitor** — one card per Pi in the active config, polled over SSH
  every few seconds: online/offline, CPU temperature, 1-min load vs. core count,
  memory use, and uptime. Unreachable Pis are shown offline rather than dropping off.
- **Run actions** — pick `provision`, `distribute-code`, `distribute-data`,
  `train` (with a dropdown of `examples/*.yaml` configs), or `fetch-checkpoint`,
  and launch it. One action runs at a time; **Stop** kills `torchrun` on every node.
- **Live training metrics** — rank 0's `@METRIC` stream is parsed into a live loss
  curve and an epoch table (loss / samples-per-sec / seconds).
- **Live log** — all orchestrator output streams into a console in real time.

Everything updates over a single WebSocket, so multiple browser tabs stay in sync.

| Option | Default | Purpose |
|--------|---------|---------|
| `--host` / `--port` | `127.0.0.1:8000` | bind address (use `--host 0.0.0.0` to reach it from your LAN) |
| `MULTIPI_CLUSTER` env | `config/cluster.yaml` | point at a different cluster inventory |
| `MULTIPI_POLL` env | `5` | device poll interval in seconds |

## Train your own model

Add a module with the two factories and a YAML pointing at it — nothing in
`worker/` or `orchestrator/` changes:

```python
# mymodels/net.py
import torch.nn as nn
def build_model(num_classes=2): return nn.Linear(10, num_classes)
def build_dataset(train=True): ...   # returns a torch.utils.data.Dataset
```

```yaml
# mymodels/net.yaml
model:   { module: mymodels.net, factory: build_model, args: { num_classes: 2 } }
dataset: { module: mymodels.net, factory: build_dataset }
optimizer: { name: Adam, args: { lr: 0.001 } }   # any torch.optim class
loss:      { name: CrossEntropyLoss }            # any torch.nn loss
training:  { epochs: 5, batch_size: 64, checkpoint_every: 1 }
```

Test it locally first: `python tools/local_sim.py --nproc 4 --config mymodels/net.yaml`.

## Heterogeneous Pis (different RAM)

Pis of different sizes can train together without skewing the model. By default,
each rank's per-step **batch size is sized to its capacity** (total RAM), so a
bigger Pi does proportionally more work, while every rank still runs the same
number of optimizer steps per epoch (required — gloo all-reduce is lockstep).
Each rank's gradient is then reweighted by its batch share, so the aggregated
update is exactly what a single machine would compute over the combined global
batch — i.e. **no bias** from the uneven split. The model itself stays replicated
on every Pi (data parallelism); "proportional" refers to each node's contribution
to the shared weights, not the model size.

Equal-RAM clusters are unaffected: the split collapses back to plain uniform DDP.

| Knob | Where | Default | Effect |
|------|-------|---------|--------|
| `training.heterogeneous` | config YAML | `true` | set `false` to force an equal split |
| `batch_size` | config YAML | — | reference *per-rank* batch; the global per-step batch is `batch_size × num_nodes`, redistributed by capacity |
| `MULTIPI_CAPACITY` | env, per node | total RAM | override a node's capacity weight (any positive number) |

Rank 0 emits a `plan` line at startup showing the chosen split, e.g.:

```
[monitor] heterogeneous split: capacities=['2.0GB', '2.0GB', '4.0GB', '8.0GB'] \
          batch_sizes=[32, 32, 64, 128] steps/epoch=16 global_batch=256
```

Simulate uneven nodes locally (no Pis) by passing per-rank weights:

```powershell
python tools/local_sim.py --nproc 4 --config examples/synthetic.yaml --capacities 2,2,4,8
```

## Notes & limits

- One process per Pi (4 ranks total); per-Pi parallelism via CPU threads.
- Static torchrun rendezvous via Pi 0. For crash-resilience you can later switch
  `launch.build_torchrun_cmd` to a c10d elastic `--rdzv_*` endpoint.
- The model must fit in a single Pi's RAM (data parallelism replicates it). For
  models too large for one Pi, pipeline/model parallelism would be a follow-up.
- Heterogeneous nodes are balanced by RAM-proportional batch size, not by compute
  speed. If your Pis differ more in CPU than memory, override per-node weights via
  `MULTIPI_CAPACITY` (e.g. set it to a benchmarked throughput instead of RAM).
