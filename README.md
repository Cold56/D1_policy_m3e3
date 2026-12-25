# D1 Policy M3E-3 — DynaMimic-D1 COMFix+WM-V1

Standalone pure-BASE deployment package (v1.0.0 surface) plus optional standalone training/evaluation
reproduction closure (v1.1.0 candidate, unreleased) for the frozen D1 wheeled-quadruped policy
**`DynaMimic-D1 COMFix+WM-V1`** (`M3E-3`, `random_scratch`, `seed=101`, `u1800`).

- **Policy contract:** 59D Actor observation (54D proprio + 5D command) → 16D action, history length 1.
- **Control timing:** 200 Hz physics (`sim_dt = 0.005 s`), decimation 4, **50 Hz** policy.
- **Runtime modes:** pure BASE only. The deployment/inference surface (`src/`, `assets/`, runtime
  scripts) contains no auxiliary stationkeeping, outer-loop, wheel-lock controller, training
  framework, world model, critic, optimizer or replay buffer. The optional full training and
  same-protocol evaluation closure lives under `training/` (see [TRAINING.md](TRAINING.md)).
- **Inference dependencies:** PyTorch + NumPy for the policy; `mjlab` or `Isaac Lab / PhysX` for simulation.
  No dependency on the original research repository or any local absolute path.

> **Status / safety boundary:** This is a **simulation research candidate**, not a hardware-qualified
> controller. The 320 N contact-force gate is **not** passed across all trajectories, chassis
> qualification remains **HOLD**, and this release grants **no real-hardware deployment permission**.
> See [Known limitations](#known-limitations) before running.

## Package layout

```
├── assets/policy/actor_deploy_weights.pt      # frozen deploy actor (SHA-256 cf28b56a…)
├── assets/policy/m3e3_dynamimic_comfix_wmv1_cfg.json  # frozen config (SHA-256 05e98a2c…)
├── assets/robot/mjlab/                        # d1_w0_robot.xml + 11 STL visual meshes
├── assets/robot/isaaclab/                     # dynamics URDF + dynamics USD + full-visual USD layers
├── src/d1_policy_m3e3/
│   ├── interface.py     # 59D↔54D+5D mapping, joint mappings, PD/action limits, actuator laws
│   ├── policy.py        # pure-PyTorch 59D→16D inference wrapper (standalone actor + normalizers)
│   ├── config.py        # asset paths, fail-closed SHA-256 verification, config validation
│   ├── commands.py      # pure-BASE keyboard command controller + telemetry + preflight helpers
│   ├── sensors.py       # contact-force readout helper
│   ├── sim_mjlab.py     # minimal mjlab env config + CPU XML validation
│   ├── mjlab_player.py  # interactive mjlab (MuJoCo Warp) keyboard player / preflight
│   ├── physx_env.py     # minimal Isaac Lab / PhysX env config (imported after app launch)
│   └── physx_player.py  # interactive Isaac Lab PhysX keyboard player / preflight
├── training/            # optional standalone training + E1/E2/E3 reproduction closure (unreleased candidate)
├── tests/               # CPU parity/golden tests + release hygiene/checksum + training CPU regression
├── environment/         # pinned runtime profiles and README
├── scripts/             # run_mjlab.sh, run_physx.sh, verify_cpu.sh, install_cpu_env.sh
├── licenses/            # DynaMimic Apache-2.0 and Isaac Lab BSD-3-Clause notices
├── SHA256SUMS.json      # complete release file manifest
├── PROVENANCE.md        # training/evaluation provenance and asset fingerprints
├── THIRD_PARTY_NOTICES.md
└── LICENSE              # Apache-2.0
```

## Quick start (CPU only)

```bash
# 1) Core parity, hash verification, command semantics, release hygiene
PYTHON_BIN=python3 bash scripts/verify_cpu.sh

# 2) Optional: create an isolated CPU environment (network required for pip)
bash scripts/install_cpu_env.sh
PYTHON_BIN=.venv-cpu/bin/python bash scripts/verify_cpu.sh

# 3) mjlab startup preflight (CPU-only; no GPU, window, or physics step)
CUDA_VISIBLE_DEVICES="" PYTHON_BIN=/path/to/mjlab-env/bin/python \
  bash scripts/run_mjlab.sh --dry-run-preflight

# 4) Isaac Lab / PhysX startup preflight (CPU-only; does not import Isaac Sim/Kit)
CUDA_VISIBLE_DEVICES="" PYTHON_BIN=/path/to/isaaclab-env/bin/python \
  bash scripts/run_physx.sh --dry-run-preflight
```

Both preflights return JSON with `"status": "CPU_PREFLIGHT_PASS"` and verify all 25 frozen assets,
the 59D↔54D+5D roundtrip, actor parity against direct SM-space inference, and command-controller smoke checks.

## Interactive play

The default runtime is **pure BASE**. No auxiliary mode toggles exist.

```bash
# mjlab (Python 3.13 + mjlab 1.6.0 + MuJoCo Warp 4.0.1 + GLFW)
PYTHON_BIN=/path/to/mjlab-env/bin/python bash scripts/run_mjlab.sh

# Isaac Lab / PhysX (Python 3.11 + Isaac Lab 0.54.2 + Isaac Sim 5.1.0)
PYTHON_BIN=/path/to/isaaclab-env/bin/python bash scripts/run_physx.sh [--usd-mode visual|dynamics]
```

Both entries run 200 Hz physics with 4 substeps per 50 Hz policy action, apply the exact frozen
59D→16D deploy path, and print/submit a `>320 N` contact-force alert (alerts are informational; the
policy does not enforce the 320 N gate). Optional `--out-dir DIR` writes a session summary JSON.

### Keyboard controls

| Key | Action |
| --- | --- |
| `W` / `S` | `vx` forward / backward (slew-limited) |
| `A` / `D` | `vy` left / right |
| `Q` / `E` | `wz` yaw left / right |
| `T` / `G` | raise / lower target height (held posture) |
| `R` / `F` | increase / decrease pitch within the single-gated feasible cone |
| `Space` | zero `vx, vy, wz` immediately (posture preserved) |
| `H` | home posture: height 0.35 m, pitch 0 rad |
| `C` | toggle camera `FOLLOW` / `FIXED_TOP` |
| `P` | pause / resume physics stepping |
| `Backspace` | reset robot and clear held keys |
| `Esc` | quit |

Window focus loss immediately clears held keys; motion slews to zero and posture holds.

## Frozen interface contract

| Item | Value |
| --- | --- |
| Actor schema | `d1-sm-native-5d-actor-deploy-v1` |
| Actor proprio | 54 = `g_b(3), w_b(3), qj_rel_isaac(16; wheel pos zeroed), vj_isaac(16), last_action_sm(16)` |
| Command | 5 = `[vx (m/s), vy (m/s), wz (rad/s), target_height (m), target_pitch (rad)]` |
| Actor frame | 59D = 54D proprio + 5D command, history length 1 |
| Actor network | velocity encoder MLP `5→2048→1024→512→256→32` (tanh latent), decoder `86→2048→1024→512→256→16`, input/goal normalization `min_std_floor=0.05`, zero dims `[9,13,17,21]` |
| Action | 16D Isaac leg-major `[FL hip,thigh,calf,wheel, FR …, RL …, RR …]`; network clamps in SM leg-then-wheel space before remapping |
| Physics / control | `sim_dt=0.005 s` (200 Hz), decimation `4`, policy step `0.02 s` (50 Hz) |
| Default pose | `[0.0, 0.8, -1.5, 0.0] × 4` (Isaac order); spawn height 0.4524 m (URDF), 0.48 m (MJCF init) |
| Leg PD gains | hip `Kp=100, Kd=4.0`; thigh/calf `Kp=80, Kd=2.5`; effort limit ±80 N·m; vel limit 20 rad/s |
| Wheel law | `tau_w = clip(2.5*a_w - 0.5*dq_w, -12, 12)` N·m; vel limit 30 rad/s |
| Action scales / offsets | legs `hip 0.125, thigh 0.25, calf 0.25`, offsets `0, 0.8, -1.5`; wheels `5.0`, offset `0` |
| Joint limits | hip `[-0.7854, 0.7854]`, thigh `[-1.8326, 3.4034]`, calf `[-2.72, -0.85]`; wheels raw action `[-6, 6]` |
| Command ranges | `vx [-0.40, 0.40]`, `vy [-0.30, 0.30]`, `wz [-0.45, 0.45]`, `h [0.28, 0.45]`, `pitch [-0.21, 0.21]` |
| Default command | `[0, 0, 0, 0.35 m, 0]`; height slew `0.04 m/s`; pitch slew `0.16 rad/s` |
| Pitch gate | `p_exec = p_cmd · clip((h - 0.30)/0.10, 0, 1)` applied exactly once |
| Observation scaling | Isaac Lab 59D frame uses `w_b × 0.25`, `cmd_vel × (2,2,0.25)`, `vj × 0.05`; the deploy actor undoes these scalings internally |

## Assets and checksums

All 25 packaged assets are SHA-256 pinned in `src/d1_policy_m3e3/frozen_assets.py` and
`SHA256SUMS.json` covers every release file. Core values:

| Asset | SHA-256 |
| --- | --- |
| `assets/policy/actor_deploy_weights.pt` | `cf28b56adeb8a78330e4967d961ed61735c8f5d70209eab9778ecd95c8bac12a` |
| `assets/policy/m3e3_dynamimic_comfix_wmv1_cfg.json` | `05e98a2c3801ba9aedc5f17ff58ce3dce1ddeffb641cef7cf5c5fc34703dce9d` |
| `assets/robot/mjlab/d1_w0_robot.xml` | `5379e1276193f48f17adda251b2a49619ccb3d51c0b45d618c469f13aa2dc77a` |
| `assets/robot/isaaclab/d1_installed_dynamics_only.urdf` | `225b636cc67cb640774896363c464443990eb6714c55a7e3b72334d3bc75958c` |
| `assets/robot/isaaclab/dynamics/d1_installed_dynamics_only_usd/d1_installed_dynamics_only.usd` | `13c60968a13ccb3965a33e6bcc1bae51d2d8ac0f7e2624239abc34ffdbeb9bd7` |

Only the deploy actor (22.9 MB) is shipped; full training checkpoints, world-model
weights, critic, optimizers, replay data and historical policies are intentionally absent.

## Training and evaluation reproduction (optional, v1.1.0 candidate)

The `training/` directory contains the isolated standalone closure for reproducing
`DynaMimic-D1 COMFix+WM-V1` training and same-protocol evaluation: official DynaMimic fixed-commit
physics subset + license, D1 16-DoF dynamics/COMFix/WM-V1, full reward/curriculum (including the
`iter 500→1100` lateral-scrub ramp), Actor/Critic/WM joint training, CUDA Graph engineering fixes,
checkpoint/resume, dependency lock and E1/E2/E3 evaluation entries. See [TRAINING.md](TRAINING.md)
(English) / [TRAINING.zh-CN.md](TRAINING.zh-CN.md) (中文) and `training/reference_metrics.json`.

> **Status:** v1.1.0 is an **unreleased construction candidate**. `main` publishes the source
> candidate, but no `v1.1.0` tag/Release exists. CPU preflight, CPU mock regression and evaluation
> preflights pass; a fresh full GPU retrain and fresh GPU evaluation are **NOT_RUN** and require
> separate authorization. CPU mock/preflight passing is not a GPU reproduction result.
>
> **Reliability guards (Supervisor P1/P2):** training and E1/E2/E3 verify the canonical frozen
> contract path/SHA-256 fail-closed before CUDA/Isaac Lab initialization or physics
> (`frozen_contract.py`), and share UTC-backed abnormal-exit evaluation wall settlement
> (`repro_ledger.py`); see `TRAINING.md` §4.4.

## Provenance and contribution

This package deploys the frozen `M3E-3` actor from the D1 research mainline:

- **Upstream method:** *DynaMimic: A Physics-Informed World Model for Humanoid Motion Tracking*
  (Xing et al., arXiv:2611.32944v2), official repository
  <https://github.com/AgibotTech/Dynamimic>, pinned commit
  `635a38501fbf0ee56e60ded9a1ee4f780cbbfa11` (2026-12-15), **Apache-2.0**.
  The deployment surface bundles no upstream source code or pretrained weights; the upstream
  license text is retained in `licenses/`. The optional `training/` closure vendors only the seven
  verbatim low-level physics files (with license and hashes in `training/PROVENANCE.md`).
- **D1 COMFix+WM-V1 adaptation:** D1 16-DoF wheeled-quadruped task/physics/actuator contract,
  `COMFix` correction of the nominal center-of-mass double-counting defect, and `WM-V1` additive
  body-frame linear/angular velocity supervision (`wmv1_add_vb_wb_loss: false → true`, 1/44 weight
  with zero dilution of the base loss). Candidate was trained from random scratch, seed 101, 1800
  iterations, single variable vs the frozen COMFix baseline.
- **Evaluation boundary:** dual-engine mjlab/PhysX evaluation, 62 s holds, 320 N shock rate, L2/L3
  world-model diagnostics and independent review are summarized in `PROVENANCE.md`. The single seed
  and research-candidate status are explicitly preserved.

## Known limitations

- **Simulation research candidate only** — not hardware-qualified, not safety-certified, no
  onboard hard real-time guarantee. **No real-hardware deployment permission is granted.**
- **320 N gate not globally passed:** all **five mjlab 62 s holds** peak at `Fz = 360–381 N`
  (>320 N; COMFix 218–230 N); PhysX holds peak at 287–313 N. Dynamic `>320 N` event rate fell
  19.8% (mjlab) / 13.7% (PhysX) vs COMFix but peak `Fz` **increased 39.6% / 7.9%** (to 850.9 N /
  892.9 N); the PhysX contact-force gate is 18/26 and overall pass 16/26. Survival, position
  precision and contact safety are separate claims. `>320 N` alerts are informational only.
- **Chassis qualification remains HOLD**; the 112-case held-out set remains sealed and was not run.
- **Single training lineage / single seed (`seed=101`)** including one thermal-stop resume (CPU
  100 °C emergency stop was an emergency protection event, not a recommended operating
  temperature) — no statistical generality or multi-seed confidence interval is claimed.
- **Trade-offs:** `pitch ±10°` hold drift increased vs COMFix in both engines; L3 regressions are
  limited to specific scale/track/horizon/metrics (see `TRAINING.md` §7.3); corrected paired CPU
  evaluation supports only partial state-distribution dependence (legacy paired slices suspended
  per `ERR-M3E3-CPU-01..04`).
- **Scope:** DR=0, nominal COM and nominal friction only; `EE_0.5m` is a virtual reference-point
  metric, not a measured mechanical-arm end-effector; no complex-terrain, manipulator-arm or
  real-hardware generalization is claimed.
- **Pure BASE only:** no auxiliary stationkeeping, outer-loop drift compensation, wheel-lock, or
  fall-recovery controller is included; the operator is responsible for supervision, e-stop and
  safety limits.
- **Verification scope:** CPU inference/interface parity, CPU training mock/preflight, CPU
  evaluation preflights and checksum/hygiene checks were executed without GPU/simulation; full GPU
  retrain/evaluation and standalone E3 wrapper GPU equivalence remain **NOT_RUN** and must be
  separately authorized/executed. `main` publishes the source candidate, but **v1.1.0 is not
  formally released** (no v1.1.0 tag/Release).

## License

Apache-2.0 for first-party code, documentation, policy weights, and the project-authorized D1
deployment robot assets; third-party components retain their own licenses. See `LICENSE`,
`NOTICE`, `THIRD_PARTY_NOTICES.md`, and `licenses/`.

中文说明见 [README.zh-CN.md](README.zh-CN.md)。
