# Environment locks

Three runtime profiles are supported; none is required for the other.

| Profile | Python | Purpose | Lock file |
| --- | --- | --- | --- |
| CPU inference / tests | 3.13 (also verified on 3.11.16 with torch 2.7.0/numpy 1.26.4) | Actor forward, interface parity, command/preflight checks | `environment/requirements-cpu.txt` |
| mjlab interactive | 3.13.15 | MuJoCo Warp keyboard player and `--dry-run-preflight` | `environment/requirements-mjlab.txt` |
| Isaac Lab / PhysX interactive | 3.11.16 | Isaac Sim 5.1.0 / Isaac Lab 0.54.2 keyboard player and `--dry-run-preflight` | `environment/requirements-physx.txt` + NVIDIA Isaac Sim/Lab install |

`scripts/install_cpu_env.sh` creates a local `.venv-cpu` with the CPU lock and installs this package in editable mode (`--no-deps`). GPU/simulator packages are intentionally not installed by that script.

The package has no runtime dependency on a training framework, differentiable world model, optimizer, replay buffer, or the original research repository.
