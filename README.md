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

## Notes & limits

- One process per Pi (4 ranks total); per-Pi parallelism via CPU threads.
- Static torchrun rendezvous via Pi 0. For crash-resilience you can later switch
  `launch.build_torchrun_cmd` to a c10d elastic `--rdzv_*` endpoint.
- The model must fit in a single Pi's RAM (data parallelism replicates it). For
  models too large for one Pi, pipeline/model parallelism would be a follow-up.
