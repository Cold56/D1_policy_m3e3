# Environment locks

Four runtime profiles are supported; none is required for the other.

| Profile | Python | Purpose | Lock file |
| --- | --- | --- | --- |
| CPU inference / tests | 3.13 (also verified on 3.11.16 with torch 2.7.0/numpy 1.26.4) | Actor forward, interface parity, command/preflight checks | `environment/requirements-cpu.txt` |
| mjlab interactive | 3.13.15 | MuJoCo Warp keyboard player and `--dry-run-preflight` | `environment/requirements-mjlab.txt` |
| Isaac Lab / PhysX interactive | 3.11.16 | Isaac Sim 5.1.0 / Isaac Lab 0.54.2 keyboard player and `--dry-run-preflight` | `environment/requirements-physx.txt` + NVIDIA Isaac Sim/Lab install |
| Training reproduction + CPU mock / E1/E2 | 3.13.15 | Full `training/` closure: torch 2.14.1+cu130, mjlab 1.6.0 (pinned commit), MuJoCo Warp 4.0.1 | `environment/requirements-train.txt` + `environment/requirements-train.lock.txt` |

`scripts/install_cpu_env.sh` creates a local `.venv-cpu` with the CPU lock and installs this package in editable mode (`--no-deps`). GPU/simulator packages are intentionally not installed by that script.

The deployment package has no runtime dependency on a training framework, differentiable world
model, optimizer, replay buffer, or the original research repository. The optional `training/`
directory vendors its own minimal SuperMimic/DynaMimic closure and uses
`environment/requirements-train.txt` (training, E1, E2) or `requirements-physx.txt` (E3).
CPU-only verification for the training closure: `bash training/verify_cpu.sh`; live runs share the
cumulative budget ledger `runs/m3e3_repro_budget_ledger.json` (created only on live runs).
