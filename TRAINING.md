# Training & Evaluation Reproduction — `DynaMimic-D1 COMFix+WM-V1` (M3E-3)

Standalone reproduction closure for training and same-protocol evaluation of the frozen D1
wheeled-quadruped candidate **`DynaMimic-D1 COMFix+WM-V1`** (`M3E-3`, `random_scratch`, `seed=101`,
`1800` iterations, `1024` envs).

> **Status of this build:** this is an **unreleased v1.1.0 construction candidate**. Verified in the
> isolated construction round: CPU preflight, CPU mock joint-training regression (synthetic data,
> **not physics**), CPU evaluation preflights, static release hygiene and deployment v1.0.0
> compatibility. **A fresh full GPU 1,800-iteration retrain and fresh GPU E1/E2/E3 evaluation are
> `NOT_RUN`** and require separate user authorization. CPU mock/preflight passing does **not** mean
> full GPU reproduction succeeded. The recorded single-seed reference results are quoted from the
> historical M3E-3 run and are stored in `training/reference_metrics.json`.

中文版见 [TRAINING.zh-CN.md](TRAINING.zh-CN.md).

---

## 1. Reproduction target and frozen artifacts

| Item | Value |
| --- | --- |
| Candidate | `DynaMimic-D1 COMFix+WM-V1` |
| Stage | `M3E3_DYNAMIMIC_COMFIX_WMV1_1800` |
| Init / seed / iterations | `random_scratch` / `101` / `1800` |
| Sole scientific variable vs `DynaMimic-D1 Vanilla-COMFix` | `wm.wmv1_add_vb_wb_loss: false → true` (additive `v_b/w_b` MSE over `/44.0`, 0% base-loss dilution) |
| Frozen config | `training/configs/d1_loco/sm_native_5d_m3e/m3e3_dynamimic_comfix_wmv1_cfg.json` (`sha256=05e98a2c3801ba9aedc5f17ff58ce3dce1ddeffb641cef7cf5c5fc34703dce9d`, identical to `assets/policy/m3e3_dynamimic_comfix_wmv1_cfg.json`) |
| Recorded contract | `training/configs/d1_loco/sm_native_5d_m3e/m3e3_comfix_wmv1_contract.json` (`sha256=016608c8d703f83225c3886e930ae3a9355d8f66e3fb2cb151f12d019d02d1e6`; embedded legacy governance fields are archival only) |
| Frozen deploy actor (reference) | `assets/policy/actor_deploy_weights.pt` (`sha256=cf28b56adeb8a78330e4967d961ed61735c8f5d70209eab9778ecd95c8bac12a`) |
| Reference final checkpoint (not shipped) | `ckpt_iter_001800.pt` (`sha256=3acdcc7567eba6108fb913c219f85e8fc3fd66639f8c5d90d6e555c63b220487`) |
| Actor interface | 54D proprio + 5D command → 59D input (history 1) → 16D action |
| Timing | physics 200 Hz (`sim_dt=0.005 s`), decimation 4, policy 50 Hz (`step_dt=0.02 s`) |

The deployment surface (`src/d1_policy_m3e3/`, `assets/`, `scripts/run_mjlab.sh`,
`scripts/run_physx.sh`) and frozen weights/config are preserved from v1.0.0. The training closure is
under `training/`; no original private research workspace or machine-local absolute path is required, and it has no
hidden dependency on installed `supermimic` / `supermimic_d1` packages (vendored copies at
`training/supermimic_d1/` are inserted ahead of `sys.path`).

## 2. Contents and provenance

`training/` contains the minimal dependency closure extracted from the frozen M3E-3 production path:

```
training/
├── configs/d1_loco/sm_native_5d_m3e/   # frozen M3E-3 config + recorded contract (exact bytes)
├── scripts/d1_loco/
│   ├── sm_native_5d/                   # D1 interface, env cfg, rewards, native core, eval probes
│   ├── sm_native_5d_m3e/               # D1 dynamics, COMFix, WM-V1 learner, CUDA Graph fixes,
│   │                                   # training loop, launcher, standalone E1/E2/E3 eval entries
│   ├── pure_5d_p0/, pure_5d_v2/        # trimmed 5D evaluation protocol helpers
│   └── sm2x_common.py
├── supermimic_d1/                      # vendored SuperMimic core + D1 task/robot/reward modules
├── third_party/dynamimic_official/     # 7 verbatim official DynaMimic files + Apache-2.0 LICENSE
├── licenses/                           # DynaMimic / SuperMimic / mjlab Apache-2.0 texts
├── FROZEN_TRAIN_ASSETS.json            # SHA-256 manifest of the training closure
├── reference_metrics.json              # public reference metrics from the recorded run
├── PROVENANCE.md                       # file hashes and exact path/entry adaptations
└── THIRD_PARTY_NOTICES.md
```

Inside `training/scripts/d1_loco/sm_native_5d_m3e/`, `repro_ledger.py` implements the standalone
cumulative budget ledger (`runs/m3e3_repro_budget_ledger.json` by default, created only by live
runs) and shared script soft wall-budget helpers. `frozen_contract.py` is the single fail-closed
contract loader shared by training and E1/E2/E3: it accepts only the canonical in-repository path
`training/configs/d1_loco/sm_native_5d_m3e/m3e3_comfix_wmv1_contract.json` with exact SHA-256
`016608c8d703f83225c3886e930ae3a9355d8f66e3fb2cb151f12d019d02d1e6`; `--contract` overrides,
modified budget caps, same-content files at another path and symlinks are rejected with
`CONTRACT_BLOCKED` before CUDA initialization, Isaac Lab startup or physics stepping.

- **Official DynaMimic (Apache-2.0):** <https://github.com/AgibotTech/Dynamimic>, commit
  `635a38501fbf0ee56e60ded9a1ee4f780cbbfa11` (tag `v1.0.0`), paper arXiv:2611.32944v2. The seven
  low-level physics modules (`phys_backend/{matrix_ops,rotations,spd_solve,fixed_spd,tree_ops,neural_linear}.py`
  and `learners/atomic_optimizer.py`) are vendored **verbatim** and loaded into private namespaces
  by `_official_loader.py`; exact SHA-256s are in `training/PROVENANCE.md`.
- **Included closure:** D1 16-DoF rigid-body dynamics port (`D1Dynamics`, NV=22, CRBA/RNEA,
  FP32 Cholesky/implicit backward via the official modules), D1 contact wrench model with fixed
  wheel torque arms `(0.11, 0.11, 0.02)`, **COMFix** (`com_offset = raw_com - nominal_base_ipos`,
  zero double-counting), **WM-V1** additive `v_b/w_b` loss, Actor/Critic/WM joint learners,
  ReplayBuffer, optimizer construction (fused capturable Adam + Muon on hidden MLP layers),
  command sampler, full reward/curriculum, dual CUDA Graph engineering fixes, sparse 200 Hz
  telemetry, checkpoint/resume, and standalone E1/E2/E3 evaluators.
- **Licenses:** Apache-2.0 for first-party code/docs and the project-authorized D1 robot assets;
  DynaMimic and SuperMimic subsets Apache-2.0; mjlab Apache-2.0 (external dependency pinned to
  `HybridRobotics/mjlab_research` commit `379c55e88b1dec73f93943e524a879b2ebbf45c5`).
  Full adaptations and hash tables are in `training/PROVENANCE.md` and
  `training/THIRD_PARTY_NOTICES.md`.
- **Intentional exclusions:** no auxiliary stationkeeping/D_VIO controllers, manipulator-arm
  research, M4 experiments, historical unrelated scripts/ledgers/checkpoints/replay buffers,
  private auth tokens/Watchdog daemon, or sealed final-test cases are included.

## 3. Environment and dependency lock

The recorded training/evaluation environment used **Python 3.13.15**, **torch 2.14.1+cu130**,
**mjlab 1.6.0** (`mjlab_research` commit `379c55e8…`), **mujoco-core 4.0.1**, **mujoco-warp 4.0.1**,
**warp-lang 1.20.0+cu12**, **tensordict 0.15.6**, **scipy 1.18.1**, **triton 3.8.0**,
**rsl-rl-lib 5.5.2**, **glfw 2.11.0**, **imageio 2.38.2**, **pillow 13.0.0**.
Pinned files:

- `environment/requirements-train.txt` (direct pinned packages)
- `environment/requirements-train.lock.txt` (full resolved freeze of the recorded venv)
- `environment/requirements-physx.txt` (Isaac Lab / PhysX evaluation runtime, Python 3.11:
  torch 2.7.0, numpy 1.26.4, gymnasium 1.2.1 + Isaac Sim 5.1.0 / Isaac Lab 0.54.2)

Example setup (network required):

```bash
PYTHON_BIN=/path/to/python3.13
"${PYTHON_BIN}" -m venv .venv-train
.venv-train/bin/python -m pip install -U pip
.venv-train/bin/python -m pip install -r environment/requirements-train.txt
```

Do **not** install `supermimic` / `supermimic_d1` to override the vendored closure; the entry points
prepend the vendored paths automatically. CPU preflight/mock does not need a GPU and should run with
`CUDA_VISIBLE_DEVICES=""`. `--live-gpu` requires an NVIDIA CUDA GPU and a compatible mjlab/warp
installation. E3 (`eval_physx.py`) additionally requires the Isaac Lab 0.54.2 / Isaac Sim 5.1.0
environment (Python 3.11).

## 4. Training algorithm and complete closure

### 4.1 Model and state layout

| Component | Architecture / settings |
| --- | --- |
| Full state | 45D: base position (3) + base quaternion wxyz (4) + joint positions (16, Isaac leg-major) + base linear velocity world (3) + base angular velocity world (3) + joint velocities (16) |
| Observation / context | Actor input 54D proprio + 5D command (total 59D, history 1); WM sim context 4D `[foot_friction(1), base_com(3)]`; contact tensor 4 substeps × 5 contact groups (4 wheels + robot) × 13D = 260D |
| World-model dynamics | Official DynaMimic Lagrangian physics + D1 port; dynamics MLP `1024→1024→1024` (LayerNorm/SiLU, zero-init residual head), residual generalized force NV=22 (`res_scale=5.0`), 2 model substeps (`model_substeps=2`), `refresh_every=4`, `factor_once=true`, `cached_spd_backward=true`, strict FP32 SPD solve, reverse BF16 disabled; contact loss weight 1.0, residual loss weight 0.001, contact force filter `phys_max_contact_force_bw=0.0` |
| COMFix | `com_offset = raw_com - nominal_base_ipos` (`com_offset_mode="delta_from_nominal_base_ipos"`); nominal context produces exact `0.0` offset |
| WM-V1 | Additive direct `v_b/w_b` MSE with nominal errors `0.15 m/s` and `0.25 rad/s`, weights `44.444444` and `16.0` over base width `44.0` (0% dilution); all other loss terms unchanged |
| Actor | `Native5DMultiEncoderAE`: velocity encoder MLP `5→2048→1024→512→256→32` (tanh latent), decoder `86→2048→1024→512→256→16`, input/goal normalization `min_std_floor=0.05`, zero dims `[9,13,17,21]`, action clamp in SM space then Isaac mapping |
| Critic | 51D input (`rep_state 42` + command 5 + sim_ctx 4) → MLP `256→128→1` |
| Optimizers | Fused capturable Adam (lr `2e-4`, betas `(0.9,0.999)`, policy beta2 `0.95`) on non-hidden params; Muon (`adjust_lr_fn="match_rms_adamw"`) on hidden linear weights of sequential MLPs; WM `AtomicOptimizerGroup` snapshots/rejections active; gradient clipping: WM max-norm 1.0, actor max-norm 1.0 + value clip 0.1, critic max-norm 1.0 |
| ReplayBuffer | Ring buffer `buffer_size=128` steps × `1024` envs (131,072 transitions), schema `{state, action 16, prev_action 16, command 5, terminated, truncated, sim_ctx 4, contact 260}`; contiguous causal sequence windows; surplus telemetry counters only (no high-force filtering) |

### 4.2 Command sampler

Fixed 5D command envelope: `vx ∈ [-0.40, 0.40] m/s`, `vy ∈ [-0.30, 0.30] m/s` (bidirectional,
supercritical min `|vy|=0.12`), `wz ∈ [-0.45, 0.45] rad/s`, `h ∈ [0.28, 0.45] m`,
`pitch ∈ [-0.21, 0.21] rad`; default/spawn reference height `0.35 m`; height slew `0.04 m/s`, pitch
slew `0.16 rad/s`; resampling interval `4–7 s`; pitch single gate
`p_exec = p_cmd · clip((h − 0.30)/0.10, 0, 1)` applied exactly once. Seven family shares:
`standing 0.15`, `single_vx 0.15`, `single_vy_bidir 0.25`, `single_wz 0.15`, `height_pitch 0.10`,
`stop_go_reversal 0.15`, `coupled_5d 0.05`.

### 4.3 Environment, rewards, curriculum stages, steps and seeds

Simulator: mjlab 1.6.0 / MuJoCo Warp 4.0.1, `1024` parallel envs, episode length `20 s`,
`dr_level=0` (startup DR disabled; nominal friction 1.0 and nominal COM), domain metadata in 4D
`SimContext`. Reward weights (frozen config `rewards.weights`, all active unless noted):

`track_lin_vel_x 1.5`, `track_lin_vel_y 2.8`, `track_ang_vel 1.5`, `track_height 2.5`,
`track_pitch 1.5`, `orientation_target -1.0`, `lin_vel_z -1.5`, `ang_vel_xy -0.05`,
`action_rate -0.025`, `dof_pos_limits -10.0`, `stand_still_vel -1.5`, `posture_lr_symmetry -0.3`,
`posture_wheel_tilt -1.5`, `joint_torques_l2 -2e-5`, `joint_power -1e-4`, `alive_upright 2.5`,
`foot_stance_x -0.6`, `foot_stance_y -0.8`, `foot_excess_lift -0.6`, `stop_foot_settle -0.6`,
`wheel_kinematic_consistency -0.35`, `wheel_lat_scrub_proxy -0.25 × curriculum_scale`,
`wheel_action_saturation -0.25`, `stand_still_wheel_vel -0.45`, `leg_vel_l2 -5e-4`,
`foot_touchdown_vel 0.0`, `zero_cmd_axis_drift 0.0`.

**All training stages (single continuous run, no manual multi-stage resume selection; only crash/
thermal graceful resume):**

| Iterations (1-based) | Stage / behavior | Updates & curriculum |
| --- | --- | --- |
| `1–15` | Replay/warm-up environment fill (`warmup_steps=16`; observations/actions/contact inserted, normalization updated) | No WM/actor/critic optimizer updates |
| `16–19` | Warm-up update iterations (`it >= 16`); both `D1CapturedUpdate` wrappers run `warmup=4` eager steps | 2 WM batches + 2 policy batches per iter; lateral-scrub reward scale = `0.0` |
| `20` | CUDA Graph capture + first replay for WM and policy learners (dual capture; GC/Triton kernel guard) | Captured replay tracked from here |
| `21–22` | Steady-replay gate window; gate executed after iter 22 (`required_pass_before_iter=22`, `min_consecutive_steady_replays=2`) | Requires captured graphs, 2 consecutive steady replays, finite losses/grads, VRAM < `6144 MiB`, wheel `Fz` negative-fraction check; on failure writes `pre_long_training_gate_failure.json` + emergency checkpoint and exits non-zero |
| `23–500` | Long training (pure BASE, frozen reward set); lateral-scrub curriculum scale still `0.0` (`<= start_iter=500`) | WM `2×1024×H8`, policy `2×1024×H12`, critic 40 minibatch updates/iter; 200 Hz sparse telemetry at milestone `16` (iters 16–31) and `450` (450–465) |
| `501–1099` | Linear lateral-scrub curriculum ramp: `scale = (it − 500) / (1100 − 500)` applied only to `wheel_lat_scrub_proxy` weight `-0.25` | All other rewards unchanged; sparse telemetry at milestone `900` (900–915) |
| `1100–1800` | Full reward scale (`1.0`); final training to `1800` | Sparse telemetry at `1350` (1350–1365) and `1800` (it is `>= max_iters` so its window is `1785–1800`); milestone checkpoints `100, 450, 900, 1350, 1800`; rolling checkpoints every `50` iters (2 newest non-milestone kept); passive diagnostics at milestone checkpoints and FP32 SPD at `1800` |

- **Planned iteration/step counts:** `1800` iterations; `1024` env steps per iteration ⇒
  **1,843,200 planned train env steps** (`7,372,800` physics substeps @ 200 Hz); `3570` WM updates
  and `3570` Actor/Critic updates (`2 × (1800 − 15)`); `71,400` critic minibatch steps
  (`20 × 3570`). Contract hard caps: `1,960,000` auto env steps, `3` GPU launches, `750 s` per
  launch, `1050 s` cumulative train wall, `3800` WM/Actor updates, `76,000` critic MB steps,
  `6144 MiB` compute VRAM cap. The recorded run consumed `1,893,376` env steps / `3,668` updates /
  `73,360` critic MB steps due to conservative overlap billing across one thermal resume.
- **Telemetry:** training 200 Hz recording is sparse (`milestones [16, 450, 900, 1350, 1800]`,
  window `16` iterations each, first `16` envs × `16` iters × 4 substeps, hook installed as a
  conditional wrapper on `metrics_manager.compute_substep` with zero extra ops outside windows).
- **Random seeds:** training default `101` (cold start enforces `101`); Python/NumPy/Torch
  CPU/CUDA seeded; evaluation seeds `9001`/`9002` for the 26-scenario suite.
- **Determinism:** no bitwise determinism across different GPUs/driver/CUDA versions is claimed;
  resume restores RNG state and is exact on the CPU mock regression.

### 4.4 CUDA Graph engineering fixes and checkpoint/resume

- Dual `D1CapturedUpdate` wrappers (`wm_learner`, `policy_learner`, `warmup=4`), with GC guard,
  safe Triton kernel discovery (`_safe_find_triton_compiled_kernels`), pre-warmed device-resident
  `SM↔ISAAC` permutation index caches before capture, and **no silent eager fallback**.
  `SteadyReplayTrackedCapture` counts steady-state replays and enforces `>=2` before long training.
- Checkpoint schema `d1-sm-native-5d-m3e2-ckpt-v2`, atomic temp-file write + `os.replace`:
  dynamics/actor/critic state dicts, WM/actor/critic optimizer states (Adam + Muon), replay buffer
  storage + telemetry, normalizer digest, full RNG states (Python, NumPy, Torch CPU/CUDA), latent
  scrub curriculum scale, accounting. `ENG-FIX-RESUME` restores all optimizers/RNG/curriculum and
  marks the replay seam truncated; resume validates config/contract SHA-256, iteration `>=21`,
  complete optimizer slots/replay fields, and checkpoint SHA vs the prior ledger.
- Rolling 50-iteration checkpoints keep the newest 2 non-milestone checkpoints; milestones
  `100/450/900/1350/1800` are always retained. Graceful exit margin is enforced `>=20 s`
  (`--grace-exit-margin-s 25` default, `safe_train_wall_s = min(max_train_wall_s, watchdog_wall_s − grace)`).
  Consecutive soft-cooldown events (`max_consec_cooldowns=6`) send `SIGTERM` to trigger a clean
  checkpoint save; the window-frame walls are preserved (`--max-train-wall-s 720` default).
- **Resume graph-compatibility revalidation (new process):** a resumed run never inherits the
  previous process's graph gate. `run_m3e2_train.py` resets resume gate state, waits for **new
  process** capture of both `D1CapturedUpdate` wrappers and `>=2` consecutive steady replays
  (`resume_graph_gate_ready`), then runs the full gate with `require_captured=True` and writes
  `resume_graph_gate.json` (or `resume_graph_gate_failure.json`). It fails closed if not verified
  within 12 resumed iterations, suppresses rolling/milestone checkpoint writes before verification,
  and rejects resume starts with fewer than 7 iterations remaining (`1,800 - start >= 7`).
- **Cumulative training ledger and hard-stop accounting:** training, E1, E2 and E3 share one
  file-locked ledger (`runs/m3e3_repro_budget_ledger.json` by default; override only with
  `--budget-ledger`, using the same file for the whole authorized campaign). Training and
  evaluation buckets never borrow from each other. Each training launch is billed at start
  (`gpu_launches`) and checked against cumulative caps before any GPU work; progress, checkpoint
  SHA-256/iteration/config/contract/run-dir binding and current wall time are persisted
  incrementally. Resume requires the checkpoint SHA and iteration to match the ledger's bound last
  checkpoint, the original out-dir, and matching config/contract/stage lineage. If a launch is
  hard-stopped without finalization, the next ledger access reconciles it conservatively:
  completed progress + **one uncertain iteration** is charged for environment steps/updates, and
  wall time = last recorded wall + `max(1 s, 2 × last-iteration duration)` (capped by the launch
  wall). Graceful failure finalizes actual deltas from `campaign_ledger.json`; unavailable deltas
  fall back to the same conservative charge.
- **Frozen contract immutability:** all public training/E1/E2/E3 entries call the unified
  `frozen_contract.load_verified_contract()` before CUDA initialization, Isaac Lab startup or any
  physics step. The canonical path and full-file SHA-256 above are mandatory; the contract cannot
  be redirected with `--contract`, replaced by a modified file, copied to another path (even with
  identical bytes), or supplied through a symlink. Any mismatch fails closed with
  `CONTRACT_BLOCKED` and non-zero exit, while valid CPU preflights remain supported.
- **Evaluation abnormal-exit wall accounting (P2):** normal evaluation progress uses the in-process
  monotonic clock through `EvalRunAccounting`. `begin_eval_launch()` persists both the UTC ISO
  start time and numeric UTC epoch (`started_at_utc` / `started_epoch_s`), and each progress record
  persists UTC progress time alongside the monotonic elapsed wall. If E1/E2/E3 exits without
  finalization (during Isaac Lab initialization, CUDA startup, after partial physics steps, or
  after the last progress record), the next evaluation launch reservation reconciles the abandoned
  launch from persisted UTC timestamps and conservatively charges elapsed wall capped by that
  launch's `max_eval_wall_s`; already-billed wall is never charged twice, already-consumed steps
  are preserved, and the settlement is written to the ledger before any new cap check. Clock
  rollback/inconsistent timestamps or legacy active records lacking P2 fields fall back to the
  full remaining launch `max_eval_wall_s` (never under-billing). Corrupted ledger JSON, schema or
  counters fail closed with `BUDGET_LEDGER_CORRUPT` and are never silently reset. E1/E2/E3 share
  this one implementation.

## 5. Commands

All commands assume `cd <repo-root>` and `PY=/path/to/.venv-train/bin/python` (or an equivalent
environment from `environment/requirements-train.txt`). Add `CUDA_VISIBLE_DEVICES=""` for the
CPU-only checks below (they assert `"cuda_initialized": false`).

### 5.1 CPU preflight and CPU mock regression (0 GPU, 0 real physics)

```bash
# Training preflight: frozen manifest/config/contract, GraphDynamicsCOMFix, WM-V1 weights,
# nominal COM offset == 0, env cfg contact setup, captured wrappers (no GPU init)
CUDA_VISIBLE_DEVICES="" "${PY}" training/scripts/d1_loco/sm_native_5d_m3e/run_m3e3_comfix_wmv1_graph_launch.py --dry-run-preflight

# CPU mock joint WM + Actor/Critic + gate + sparse 200 Hz hook + RNG/curriculum resume regression
# (synthetic CPU data; NOT a physics simulation)
CUDA_VISIBLE_DEVICES="" "${PY}" training/scripts/d1_loco/sm_native_5d_m3e/run_m3e3_comfix_wmv1_graph_launch.py \
  --cpu-mock-train --out-dir runs/cpu_mock

# Convenience wrapper for all CPU regressions (training preflight/mock + E1/E2/E3 preflights)
CUDA_VISIBLE_DEVICES="" PYTHON_BIN="${PY}" bash training/verify_cpu.sh
```

### 5.2 Full GPU training from random scratch (NOT_RUN in this build; needs user authorization and GPU)

```bash
"${PY}" training/scripts/d1_loco/sm_native_5d_m3e/run_m3e3_comfix_wmv1_graph_launch.py \
  --live-gpu --out-dir runs/m3e3_seed101 --seed 101 --max-train-wall-s 720
```

- **Default flow is separate stages:** train -> E1 -> E2 -> E3. The public launcher deliberately
  exposes **no** in-process E1 diagnostics flag (passing `--run-post-train-diagnostics` is rejected
  as an unrecognized argument), so E1 cannot be silently duplicated inside training. Evaluation
  (`E1` 119,232 + `E2` 15,500 + `E3` 52,800 = **187,532 env steps**) is run separately under the
  shared cumulative evaluation cap of **195,000 env steps** (3 launches, 360 s).
- Outputs under `runs/m3e3_seed101/`: `campaign_ledger.json`, `train_metrics.jsonl`,
  `pre_long_training_gate.json`, `checkpoints/ckpt_iter_*.pt`,
  `checkpoints/actor_deploy_weights.pt`, `m3e2_train_summary.json`, milestone 200 Hz telemetry
  bundles, passive diagnostics, FP32 SPD JSON, and `resume_graph_gate.json` on resume.
- Graceful resume after a thermal/signal stop (same original `--out-dir`; checkpoint must be the
  latest checkpoint SHA/iteration bound in the cumulative ledger, non-emergency, `21 <= iteration
  <= 1793`; `--prior-ledger` is deprecated and may only alias `<out-dir>/campaign_ledger.json`):

```bash
"${PY}" training/scripts/d1_loco/sm_native_5d_m3e/run_m3e3_comfix_wmv1_graph_launch.py \
  --live-gpu --out-dir runs/m3e3_seed101 \
  --resume runs/m3e3_seed101/checkpoints/ckpt_iter_000400.pt \
  --max-train-wall-s 720 --max-consec-cooldowns 6
```

The standalone launcher does not spawn a thermal watchdog daemon or consume private auth tokens;
the user is responsible for external thermal/power supervision on their GPU machine. Script wall
limits are **soft deadlines with a cleanup reserve**; they are not an external Watchdog hard-stop
implementation. Budget caps, gate timing, rolling-checkpoint rules and conservative hard-stop
accounting are checked fail-closed. Restarting in a new out-dir still uses the same cumulative
ledger; changing/deleting the ledger to evade accounting is prohibited, and failed launches count
against the same training or evaluation bucket.

### 5.3 Same-protocol evaluation (GPU evaluation NOT_RUN in this build)

1. **E1 built-in diagnostics** (`119,232` env steps / `476,928` substeps; sensor trust, 200 Hz L2
   16 scenarios, L3 FD probes H=1/4/8/12, L4 transfer, 20 native videos/keyframes, passive + FP32
   SPD recovery):

```bash
# CPU preflight (0 GPU; retrained mode binds summary + final checkpoint + config)
CUDA_VISIBLE_DEVICES="" "${PY}" training/scripts/d1_loco/sm_native_5d_m3e/eval_builtin_diag.py \
  --checkpoint runs/m3e3_seed101/checkpoints/ckpt_iter_001800.pt \
  --train-summary runs/m3e3_seed101/m3e2_train_summary.json \
  --out-dir runs/eval_e1 --dry-run-preflight

# GPU evaluation (mjlab env)
"${PY}" training/scripts/d1_loco/sm_native_5d_m3e/eval_builtin_diag.py \
  --checkpoint runs/m3e3_seed101/checkpoints/ckpt_iter_001800.pt \
  --train-summary runs/m3e3_seed101/m3e2_train_summary.json --out-dir runs/eval_e1 --max-eval-wall-s 180
```

2. **E2 mjlab 62 s pure-BASE holds** (`5 × 3,100 = 15,500` env steps, effective window
   `t=2.0 s → 62.0 s`):

```bash
CUDA_VISIBLE_DEVICES="" "${PY}" training/scripts/d1_loco/sm_native_5d_m3e/eval_mjlab_holds.py \
  --out-dir runs/eval_e2 --dry-run-preflight
"${PY}" training/scripts/d1_loco/sm_native_5d_m3e/eval_mjlab_holds.py \
  --actor-deploy runs/m3e3_seed101/checkpoints/actor_deploy_weights.pt \
  --train-summary runs/m3e3_seed101/m3e2_train_summary.json \
  --checkpoint runs/m3e3_seed101/checkpoints/ckpt_iter_001800.pt \
  --out-dir runs/eval_e2 --max-eval-wall-s 150 [--render-keyframes]
```

3. **E3 PhysX 26 scenarios + 62 s holds** (`14 × 8 × 250 = 28,000` + `8 × 3,100 = 24,800` =
   `52,800` env steps; requires Isaac Lab 0.54.2 Python 3.11 environment):

```bash
CUDA_VISIBLE_DEVICES="" /path/to/isaaclab-env/bin/python \
  training/scripts/d1_loco/sm_native_5d_m3e/eval_physx.py --out-dir runs/eval_e3 --dry-run-preflight
/path/to/isaaclab-env/bin/python training/scripts/d1_loco/sm_native_5d_m3e/eval_physx.py \
  --actor-deploy runs/m3e3_seed101/checkpoints/actor_deploy_weights.pt \
  --train-summary runs/m3e3_seed101/m3e2_train_summary.json \
  --checkpoint runs/m3e3_seed101/checkpoints/ckpt_iter_001800.pt \
  --out-dir runs/eval_e3 --max-eval-wall-s 180
```

Standalone evaluation notes (also see `training/PROVENANCE.md`): private ledgers/auth tokens/Watchdog
gates are removed; provenance is verified via config/actor/checkpoint SHA-256 and strict
`GraphDynamicsCOMFix` state-dict loading. **Two provenance modes are explicit:** (1) frozen public
v1.0.0 reference evaluation (no `--train-summary`) requires the fixed public actor SHA
`cf28b56a…` and, for E1/E2/E3 checkpoint arguments, the fixed reference checkpoint SHA
`3acdcc75…`; (2) independently retrained evaluation (`--train-summary` + `--checkpoint`) binds a
COMPLETE training summary (`last_iter=1800`, `seed=101`, `stage`, `random_scratch`,
config/contract SHA), the final checkpoint SHA and the exported actor SHA; retrained weights are
**not** expected to equal historical reference bytes, and `reference_metrics_applicable=false` is
reported. Checkpoint files are SHA/provenance-verified before `torch.load`.

Every evaluation entry consumes from the shared cumulative evaluation ledger before launch (and
runs `--budget-ledger` checks): 119,232 + 15,500 + 52,800 = 187,532 planned env steps (cap
195,000, 3 GPU launches, 360 s), so repeating E1 or changing `--out-dir` cannot evade the caps;
failed/interrupted stages retain their incrementally charged env steps. Each entry also verifies
the canonical frozen contract path/SHA-256 before CUDA/Isaac Lab initialization; an abnormally
terminated evaluation launch is conservatively settled from persisted UTC start/progress times on
the next evaluation launch reservation (capped by its `max_eval_wall_s`; see §4.4). E3 preserves consumed step
counts and final status on normal completion (`COMPLETE`), wall interruption, exceptions and
cleanup paths; E1/E2/E3 `--max-eval-wall-s` is enforced as a script soft deadline with a 10 s
(E1/E2) or 12 s (E3) cleanup reserve before the requested budget. This is **not** an external
Watchdog hard-stop layer; operators need independent thermal/watchdog protection. E3 uses the
public deployment PhysX play environment (same USD/actuators/friction 1.0/59D interface) with the
exact 26-scenario suite and Pure-5D v2 gates; the recorded run used a private `isaac_worker_v2`
wrapper, so standalone E3 GPU parity is **NOT_RUN** and must be validated before quoting fresh E3
numbers. In all cases evaluation runs zero training updates and never touches the sealed held-out
test matrix.

## 6. Resource expectations (recorded reference run, single seed)

Reference hardware: NVIDIA GeForce RTX 5070 Ti Laptop GPU (12,227 MiB total VRAM), laptop CPU with
thread caps (`OMP/MKL/OPENBLAS/NUMEXPR/VECLIB/TORCHINDUCTOR=2`, torch threads 2, interop 1).

| Phase | Planned / cap | Recorded reference | Peak compute VRAM |
| --- | --- | --- | ---: |
| Training (1800 iters, 1024 envs) | `1,843,200` steps; caps: `1,960,000` steps, `750 s`/launch, `1050 s` total, 3 launches | 2 launches: `0→400` thermally stopped after `244.303 s` (CPU 100 °C), resume `400→1800` in `462.411 s`; `706.714 s` watchdog wall; `1,893,376` steps; `3,668` WM/Actor updates; `73,360` critic MB | `2,906 MiB` (cap `6,144 MiB`) |
| E1 built-in diagnostics | `119,232` steps | `34.189 s` wall | `1,208 MiB` |
| E2 mjlab holds | `15,500` steps | `20.864 s` wall | `380 MiB` |
| E3 PhysX 26sc + holds | `52,800` steps | `108.512 s` wall | `2,493 MiB` |
| Evaluation total | cap `195,000` steps, `360 s` | `187,532` steps, `163.565 s` | `2,493 MiB` |

**Estimated wall time:** roughly `10–12 min` for a clean 1800-iteration training run on a comparable
laptop GPU (the recorded two-launch total was `706.7 s`, including graceful save/overhead), and
`~3 min` for all three evaluations (`163.6 s` recorded). These are single-run observations, not
guarantees; speed depends strongly on GPU, CPU thermals and power limits. Memory requirement:
compute VRAM cap `6,144 MiB`; recorded peak under `3 GiB`, so a GPU with `>=6 GiB` free VRAM is
recommended (12 GiB card used in the reference run); host RAM should allow the `1024`-env replay
buffer and checkpoints (~tens of GiB during save). CPU-only preflight/mock requires no GPU and uses
<2 GiB RAM; the CPU mock regression completes in a few seconds.

## 7. Public reference metrics (recorded M3E-3 seed-101 run)

Complete machine-readable tables are in `training/reference_metrics.json`. These values are quoted
from the historical M3E-3 report (`DynaMimic-D1 COMFix+WM-V1`, single seed, reference actor
`cf28b56a…`, checkpoint `3acdcc75…`) and were **not** regenerated by this standalone package.

### 7.1 Dual-engine 62 s holds (`t=2→62 s`; format: `dxy_60s mm / dyaw_60s ° / EE_0.5m mm / tilt95 ° / fz_max N`)

| Engine | Hold | M3E-3 | COMFix (comparison) |
| --- | --- | --- | --- |
| mjlab | `stand` | `174.29 / +2.429 / 175.51 / 2.40 / 370.0` | `356.37 / +0.901 / 356.85 / 0.97 / 218.4` |
| mjlab | `height_lo` | `34.33 / +0.098 / 34.32 / 2.58 / 360.4` | `350.29 / +0.505 / 350.14 / 1.01 / 218.1` |
| mjlab | `height_hi` | `60.90 / −0.103 / 60.14 / 2.98 / 378.3` | `3871.97 / +2.385 / 3870.72 / 0.98 / 219.5` |
| mjlab | `pitch+10°` | `816.82 / +0.104 / 817.01 / 4.92 / 380.6` | `545.68 / +1.041 / 546.39 / 1.46 / 221.6` |
| mjlab | `pitch−10°` | `652.03 / −0.044 / 652.04 / 2.12 / 363.6` | `245.75 / +0.701 / 247.21 / 1.17 / 229.8` |
| PhysX | `stand` | `6.39 / −0.142 / 6.18 / 1.84 / 312.4` | `248.96 / −0.402 / 249.22 / 0.46 / 237.8` |
| PhysX | `height_lo` | `348.78 / −0.691 / 348.96 / 2.96 / 312.7` | `335.19 / −0.189 / 335.09 / 0.57 / 257.5` |
| PhysX | `height_hi` | `66.72 / −0.567 / 65.93 / 1.78 / 296.6` | `247.48 / −0.419 / 248.01 / 0.39 / 271.8` |
| PhysX | `pitch+10°` | `529.15 / +0.107 / 529.02 / 1.12 / 287.4` | `468.98 / +0.052 / 469.17 / 0.78 / 263.3` |
| PhysX | `pitch−10°` | `610.43 / +1.127 / 611.15 / 1.66 / 298.1` | `89.26 / −0.037 / 90.65 / 0.25 / 255.4` |

All M3E-3 primary and replicate holds survived (`nonwheel_max = 0.0 N`). Survival (`nw_max=0.0 N`),
position-localization precision (`dxy/EE_0.5m`) and contact-safety qualification are **separate**
claims: all **five mjlab holds** have instantaneous peak `Fz = 360–381 N > 320 N` (COMFix
218–230 N); PhysX hold peaks are `287–313 N` (≤320 N). `EE_0.5m` is a **virtual reference-point
metric**, not a measured manipulator end-effector. The scope is `DR=0`, nominal COM and friction
1.0; no complex-terrain, manipulator-arm or real-hardware generalization is claimed.

### 7.2 PhysX 26 scenarios and `>320 N` dynamic shocks (200 Hz)

| Metric | M3C-v1 | COMFix | M3E-3 |
| --- | ---: | ---: | ---: |
| `pass_rate` | `0.462 (12/26)` | `0.538 (14/26)` | `0.615 (16/26)` |
| safety / `fz≤320 N` scenario pass rate | `0.692 / 0.692` | `0.692 / 0.692` | `0.692 / 0.692` |
| falls / non-wheel support | `0 / 0` | `0 / 0` | `0 / 0` |
| `height_rmse_vs_eff_motion_m` | `0.00218` | `0.00120` | `0.00081` |
| `lean_body_p95_m` | `0.00295` | `0.00235` | `0.00245` |
| `>320 N` events (mjlab / rate per active s) | `1282 / 3.0094` | `1746 / 4.0986` | `1400 / 3.2864` |
| `>320 N` events (PhysX / rate per active s) | `325 / 3.3854` | `365 / 3.8021` | `315 / 3.2812` |
| peak `Fz` N (mjlab / PhysX) | `799.2 / 1054.7` | `609.4 / 827.5` | `850.9 / 892.9` |

Relative to COMFix, dynamic `>320 N` event rate fell `19.8%` (mjlab) / `13.7%` (PhysX), but peak
`Fz` **increased `39.6%` / `7.9%`**. The PhysX contact-force gate is `18/26` and overall pass is
`16/26`; zero falls/non-wheel support is independent of the failed force gate.

### 7.3 World-model diagnostics (E1, M3E-3)

- L2 own closed-loop RMSE `(v_b, w_b, q_j, dq_j)` at `H1/H4/H8/H12`:
  `(0.00282, 0.01068, 0.00437, 0.31766)` / `(0.01119, 0.02359, 0.00840, 0.35625)` /
  `(0.01209, 0.04672, 0.01333, 0.38572)` / `(0.01689, 0.03320, 0.01256, 0.34582)`.
- L3 finite-difference evidence is **scale-, track-, horizon- and metric-specific** (policy-specific
  comparisons, not shared physical FD for two different policies): at `eps=0.05`, `track_b1` H1
  `rg_cos 0.5720→0.7906` and `wheel4_cos 0.1286→0.7349` improve, while `track_a` H1/H4
  `rg_cos`/`wheel4_cos` are lower; at `eps=0.005`, `track_b1` `wheel4_cos` is lower at H1/H4/H8
  (`0.7378/0.7105/0.6722` vs `0.9248/0.9068/0.8827`) but higher at H12 (`0.7955` vs `0.7081`),
  `rg_cos` is lower at H1/H4 and higher at H8/H12, and `sj_cos` is lower only at H8. On `track_b2`
  (`eps=0.05`), H8/H12 `sj_cos` lower (`0.5194→0.0745`, `0.3972→0.1976`), H8/H12 `wheel4_cos`
  lower and H12 `rg_cos` lower. No global gradient-credibility uplift is claimed.
- L4 perturbation transfer: `ascent_beats_descent=true` for all compared arms; M3E-3 `base_return
  2.7562`, `wm_actor_grad_norm 0.9442`.
- **Errata-corrected paired CPU statement:** per `ERR-M3E3-CPU-01..04`, the legacy paired CPU
  wheel slice (`[3,7,11,15]`), `z/v_b` columns, `key4` rows and scenario-command/discount readings
  are invalid and suspended. Corrected evidence supports only **partial source/state-distribution
  dependence**: on Set A COMFix is better in `w_b` all horizons and `v_b` only at H4; on Set B
  M3E-3 is better in both `v_b` and `w_b` across horizons. The earlier sentence “each WM is best on
  its own state set” is withdrawn; no M4 experiment code or unpublished material is included.

## 8. Known limitations and reproduction caveats

- **Not a completed GPU reproduction:** only CPU preflight/CPU mock/static hygiene has been
  executed. Full 1800-iteration GPU retrain, fresh-process CUDA Graph capture + steady replay on
  your GPU, GPU E1/E2/E3 evaluation and E3 cross-engine GPU parity are **NOT_RUN**. CPU
  mock/preflight `PASS` does not mean real GPU reproduction succeeded. `main` publishes source but
  **v1.1.0 is not formally released** (no `v1.1.0` tag/Release).
- **Single training lineage / single seed:** one recorded `seed=101` training lineage including
  the thermal-stop resume (launch 1 stopped, resumed from iter 400) — no multi-seed confidence
  interval or statistical generality claim. GPU/CUDA/driver nondeterminism may produce numeric
  differences (not characterized as small).
- **320 N contact gate remains unmet:** all **five mjlab 62 s holds** have peak `Fz = 360–381 N`
  (>320 N; COMFix 218–230 N); PhysX hold peaks are 287–313 N. Dynamic event rate fell `19.8%`
  (mjlab) / `13.7%` (PhysX) vs COMFix, but peak `Fz` rose `39.6%` (609.4→850.9 N) / `7.9%`
  (827.5→892.9 N). PhysX contact-force gate is `18/26` and overall pass is `16/26`; survival
  (`nonwheel_max=0.0 N`), position accuracy and contact-safety qualification must be reported
  separately. Chassis qualification remains **HOLD**; no hardware permission.
- **Performance trade-offs:** `pitch ±10°` hold drift is worse than COMFix in both engines; L3
  regressions are limited to the specific scales/tracks/horizons/metrics listed in §7.3
  (`eps=0.005 track_b1 wheel4_cos` H1/H4/H8, `rg_cos` H1/H4, `sj_cos` H8; `track_b2 eps=0.05`
  H8/H12 `sj_cos`/`wheel4_cos`, H12 `rg_cos`); paired CPU L2 evidence supports partial
  state-distribution dependence only (see errata statement above).
- **Training anomalies / thermal boundary:** the recorded run had an emergency protection stop at
  CPU 100 °C during launch 1 (billed 449 iters; cleanly resumed from iter 400) — this is an
  emergency stop event, **not a recommended operating temperature** — and a transient loss spike
  at iters 1400→1410 that recovered by 1540. The standalone launcher relies on external operator
  thermal supervision; its wall limits are script soft deadlines with cleanup reserves, and
  cooldown-triggered graceful saves only occur if an external monitor provides
  `cooldown_request.json`. It does not implement an external Watchdog hard stop.
- **Evaluator wrapper difference:** standalone E3 uses the public deployment PhysX play environment
  instead of the private `isaac_worker_v2` wrapper (same USD/actuators/friction 1.0/59D interface
  and protocol gates, but GPU equivalence remains **NOT_RUN**). E2 `--render-keyframes` uses a
  best-effort offscreen renderer shim and can fail soft; E1 remains the primary source of native
  closed-loop videos/keyframes.
- **Scope and metric semantics:** results apply only to `DR=0`, nominal COM and nominal friction
  conditions; `EE_0.5m` is a virtual reference-point metric, not a measured manipulator
  end-effector, and no complex-terrain, manipulator-arm or real-hardware generalization is
  claimed. `320 N` alerts in deployment players are informational only.
- **Sealed matrix and hardware:** the sealed held-out test matrix was not run and is not included;
  0 real-hardware runs.
- **Governance/provenance boundary:** private auth tokens, private ledgers and Watchdog daemon
  dependencies were removed and replaced by the public cumulative `repro_ledger` + explicit
  provenance modes; operators must provide their own resource/thermal supervision and authorization.
  Evaluation must distinguish frozen public reference artifacts (`cf28b56a…` actor / `3acdcc75…`
  checkpoint) from retrained artifacts bound to a COMPLETE summary + final checkpoint + exported
  actor; retrained weights need not match reference bytes. License/provenance adaptations are
  listed in `training/PROVENANCE.md`.
- **Reliability guards are CPU-injected only:** frozen-contract rejection and abnormal-exit
  evaluation wall recovery are covered by CPU fault-injection tests (including `cuda_initialized=false`
  rejection before any launcher runs); real GPU process-kill/Isaac Lab-init interruption behavior
  and GPU E1/E2/E3 execution remain `NOT_RUN`.
