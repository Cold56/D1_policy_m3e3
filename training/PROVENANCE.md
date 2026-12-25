# Standalone training reproduction provenance and adaptations

This directory (`training/`) is the optional standalone **training + same-protocol evaluation**
closure for `DynaMimic-D1 COMFix+WM-V1` (`M3E-3`, `random_scratch`, `seed=101`, `u1800`). The
deployment surface (`src/d1_policy_m3e3/`, `assets/`, `scripts/run_*.sh`) and the frozen deploy
actor/config remain byte-compatible with v1.0.0.

## Frozen target

| Field | Value |
| --- | --- |
| Candidate | `DynaMimic-D1 COMFix+WM-V1` (M3E-3) |
| Stage | `M3E3_DYNAMIMIC_COMFIX_WMV1_1800` |
| Init / seed / iterations | `random_scratch` / `101` / `1800` |
| Sole scientific variable | `wm.wmv1_add_vb_wb_loss: false -> true` (direct `v_b/w_b` MSE over `/44.0`, 0% dilution) |
| Frozen config | `training/configs/d1_loco/sm_native_5d_m3e/m3e3_dynamimic_comfix_wmv1_cfg.json` (SHA-256 `05e98a2c3801ba9aedc5f17ff58ce3dce1ddeffb641cef7cf5c5fc34703dce9d`, byte-identical to `assets/policy/m3e3_dynamimic_comfix_wmv1_cfg.json`) |
| Recorded contract | `training/configs/d1_loco/sm_native_5d_m3e/m3e3_comfix_wmv1_contract.json` (SHA-256 `016608c8d703f83225c3886e930ae3a9355d8f66e3fb2cb151f12d019d02d1e6`, byte-identical to the recorded run contract; embedded legacy authorization/ledger fields are archival metadata and are not enforced by the standalone launcher; the canonical path and full-file SHA-256 are enforced fail-closed by `frozen_contract.py`) |
| Frozen deploy actor | `assets/policy/actor_deploy_weights.pt` (SHA-256 `cf28b56adeb8a78330e4967d961ed61735c8f5d70209eab9778ecd95c8bac12a`) |
| Recorded final checkpoint | SHA-256 `3acdcc7567eba6108fb913c219f85e8fc3fd66639f8c5d90d6e555c63b220487` (not shipped; train it yourself or evaluate your own reproduction) |

## Upstream DynaMimic (verbatim subset, Apache-2.0)

- Paper: *DynaMimic: A Physics-Informed World Model for Humanoid Motion Tracking* (arXiv:2611.32944v2)
- Repository: <https://github.com/AgibotTech/Dynamimic>
- Pinned commit: `635a38501fbf0ee56e60ded9a1ee4f780cbbfa11` (tag `v1.0.0`, 2026-12-15)
- License: Apache-2.0 (`training/licenses/Dynamimic-LICENSE-Apache-2.0.txt`, `training/third_party/dynamimic_official/LICENSE`)

Only the low-level physics utilities imported by the D1 port are vendored, **verbatim and
unmodified**, under `training/third_party/dynamimic_official/supermimic/src/supermimic/` and loaded
through the isolated module namespaces in `_official_loader.py`:

| File | SHA-256 |
| --- | --- |
| `phys_backend/matrix_ops.py` | `0a66aa2aca7bb22f3d1f574a2e77de639afe45c7eedde93829bf23309ede68d1` |
| `phys_backend/rotations.py` | `a414222f0ea7feccb1b1725411d33bd43d716b91b8db6c4da4ce45bfb30c1a1c` |
| `phys_backend/spd_solve.py` | `4faeb7c5b505ad90f03e9186a63dd704f5ec95d50927fd714524c2e7404ca2ba` |
| `phys_backend/fixed_spd.py` | `c653f8d0f91522cb39c44d4c624411b4f729e1e06d9b65286c3e7287a651d370` |
| `phys_backend/tree_ops.py` | `89cc08eb7994b9dff80250e5089870cb9b4467365f3873c3e81984085e4cfd9e` |
| `phys_backend/neural_linear.py` | `eec3e1683d2686a4929f37d325cd198ee8a9309e9b8e27dd72a92b26129a421c` |
| `learners/atomic_optimizer.py` | `c5851e4ca8c7607315cee0874b03b8d28abe2515cb2a7fb10b7a8faefebd400b` |

`phys_backend/__init__.py` (empty package marker) is also copied. No official pretrained A3 weights,
datasets, or unrelated official files are included.

## Vendored SuperMimic / D1 closure (Apache-2.0)

- `training/supermimic_d1/supermimic/src/supermimic/` — minimal SuperMimic core subset
  (`models.py`, `replay_buffer.py`, `sim_context.py`, `representations.py`, `learners/*`,
  `envs/world_model_env.py`, `tasks/task_spec.py`, `utils/*`), extracted from the local D1
  workspace snapshot based on <https://github.com/sammyjan/supermimic_d1.git> commit
  `446f8c98265dfe9347def3887d84b8a4e92ba90c`; upstream SuperMimic license is Apache-2.0
  (`training/licenses/SuperMimic-LICENSE-Apache-2.0.txt`).
- `training/supermimic_d1/src/supermimic_d1/` — D1 platform task/robot/reward/representation helpers
  (`constants.py`, `w0_mapping.py`, `representations.py`, `tasks/*`, `robots/w0_robot.py`,
  `rewards/*`, `envs/locomotion_world_model_env.py`).
- `training/scripts/d1_loco/` — D1 native 5D interface/rewards/env config, pure-5D trimmed
  evaluation protocol, D1 DynaMimic physics port (`d1_dynamics.py`, `d1_phys_model.py`,
  `d1_phys_contacts.py`), COMFix (`d1_comfix_model.py`), WM-V1 learner (`d1_phys_learner.py`),
  CUDA Graph wrapper (`d1_captured_update.py`, `run_m3e2_graph*.py`), training loop
  (`run_m3e2_train.py`), and standalone launch/evaluation entry points.
- `training/third_party/dynamimic_official/` — official DynaMimic subset + license.
- mjlab (`1.6.0`, Apache-2.0) is an external pip dependency pinned to
  <https://github.com/HybridRobotics/mjlab_research.git> commit
  `379c55e88b1dec73f93943e524a879b2ebbf45c5`; its license text is retained in
  `training/licenses/mjlab-LICENSE-Apache-2.0.txt`. MuJoCo / MuJoCo Warp / PyTorch / warp-lang /
  other runtime packages are external dependencies listed in `environment/requirements-train*.txt`.

## Adaptations from the frozen research workspace (no math/reward/curriculum changes)

Only path/entry-point/private-governance plumbing was adapted; training math, physics, COMFix,
WM-V1 loss weighting, rewards, command sampling, curriculum schedule, optimizer settings,
checkpoint contents and resume invariants are preserved from the frozen source.

1. **Path localization:** hard-coded workspace roots were replaced by paths derived from the repo
   root (`TRAINING_ROOT = training/`, `REPO_ROOT = repo root`). Vendored `supermimic` /
   `supermimic_d1` packages are inserted at the front of `sys.path`; D1 robot XML/meshes and frozen
   deployment assets are reused from `assets/robot/mjlab` and `assets/policy`. No original research
   repository or local absolute path is required.
2. **Private governance removal:** private authorization-token files, Watchdog process heartbeat/
   cooldown daemon requirements, private unified ledger writers, archived evidence-directory guards
   and private frozen-asset manifests were removed from the standalone entry points. The training
   closure is instead verified by `training/FROZEN_TRAIN_ASSETS.json`; the recorded contract's
   embedded `gpu_authorized=false` / `training_authorized=false` fields are archival only.
   `--live-gpu` is an explicit opt-in command that the user runs on their own authorized GPU
   environment. Budget caps, telemetry milestones, pre-long gate timing, rolling-checkpoint pruning
   and wall-margin checks remain enforced.
3. **Training hook consolidation:** `launch_m3e3.py` merges the original M3E-3/COMFix graph-launch
   hook chain (`GraphDynamicsCOMFix` override, steady-replay tracked capture, 50-iteration rolling
   checkpoints keeping two non-milestone files, key milestones `100/450/900/1350/1800`, consecutive
   soft-cooldown graceful `SIGTERM` save and wall-margin helper) without importing the private
   `run_m3e2d_comfix_graph_launch.py`/`m3e3_ledger.py` modules.
4. **Checkpoint helpers:** `sm_native_5d/checkpoint_utils.py` extracts `_atomic_torch_save`,
   `_mark_resume_seam_truncated`, `_restore_optimizer_list` verbatim from the frozen
   `train_sm_native_5d.py` so unrelated pure-5D training modules are not shipped.
5. **Minimal environment helpers:** only `sample_loco_start` is vendored from
   `supermimic_d1/envs/locomotion_world_model_env.py`; package `__init__.py` files were trimmed to
   avoid importing unrelated tasks; the local `supermimic_d1.robots.w0_robot` asset path and
   `sm_native_5d.rewards.DEFAULT_W0_XML` point to the repository MJCF asset.
6. **Evaluation wrappers:** standalone E1/E2/E3 scripts replace private ledger/auth/Watchdog gates
   with explicit provenance modes and incremental accounting. E1 reuses the frozen `m3a_diagnostics`
   / 200 Hz sensor / L2-L3-L4 protocol (119,232 steps). E2 reproduces the 5 × 62 s pure-BASE hold
   protocol (15,500 steps). E3 reproduces the 26-scenario × 4-env PhysX protocol (28,000 steps) +
   8-env 62 s holds (24,800 steps) on the deployment PhysX play environment with the same
   USD/actuators/friction/59D interface and the exact Pure-5D v2 trajectory gates
   (`eval_matrix_5d*.py` trimmed to the internal-validation protocol; historical replay and
   final-test matrix builders excluded). The recorded GPU evaluation used a larger private
   `isaac_worker_v2` wrapper; cross-engine E3 GPU parity of the standalone wrapper is therefore
   **NOT_RUN** and must be validated before claiming fresh GPU reproduction.
7. **Budget ledger, wall protection, E3 status/accounting:** private unified ledgers were replaced
   by public `repro_ledger.py` (`runs/m3e3_repro_budget_ledger.json` default, file-locked): separate
   training/evaluation buckets; 3 training launches / 1,960,000 env steps / 1050 s and 3 eval
   launches / 195,000 env steps / 360 s cumulative caps; planned evaluation is 187,532 env steps
   (E1 119,232 + E2 15,500 + E3 52,800). Failed/interrupted stages retain incremental consumption;
   reusing a new out-dir does not reset the ledger; duplicate E1 is blocked by caps and the public
   training launcher has no in-process E1 diagnostics flag. E3 writes final run status exactly once
   in accounting finalization (COMPLETE is not overwritten), preserves per-stage consumed steps on
   wall interruption/exception/cleanup, and charges every control step before stepping. E1/E2/E3
   `--max-eval-wall-s` is a script soft deadline leaving 10 s (E1/E2) or 12 s (E3) cleanup reserve;
   external Watchdog/thermal hard stop is a separate operator responsibility, not implemented by
   the scripts. Training hard-stop reconciliation conservatively charges completed progress + one
   uncertain iteration and last wall + `max(1 s, 2 × last iter duration)`; resume binding requires
   checkpoint SHA/iteration/config/contract/run-dir match in the ledger and re-verifies dual CUDA
   Graph capture + `>=2` consecutive steady replays in the new process (12-iteration window,
   `>=7` iterations remaining).
8. **Evaluation provenance modes:** frozen public v1.0.0 reference evaluation requires fixed actor
   SHA `cf28b56a…` (and fixed checkpoint SHA `3acdcc75…` when checkpoint is supplied); retrained
   evaluation requires `--train-summary` with `status=COMPLETE`, `last_iter=1800`, `seed=101`,
   stage, `random_scratch`, config/contract SHA plus final checkpoint SHA and exported actor SHA
   binding. Retrained weights need not match historical bytes; checkpoint/actor files are
   SHA-verified before `torch.load`.
9. **Frozen contract guard and abnormal-exit evaluation wall settlement:** `frozen_contract.py`
   is the single fail-closed loader for training/E1/E2/E3: only the canonical in-repo contract path
   with exact SHA-256 `016608c8d703f83225c3886e930ae3a9355d8f66e3fb2cb151f12d019d02d1e6` is
   accepted, verified before CUDA initialization, Isaac Lab startup or physics stepping; modified
   caps, `--contract` alternate paths, same-content files at other paths and symlinks are rejected
   with `CONTRACT_BLOCKED`. `repro_ledger.py` persists UTC start/progress timestamps at evaluation
   launch/progress while normal timing uses the in-process monotonic clock. An abandoned evaluation
   launch (killed during initialization or after last progress) is settled on the next launch
   reservation from persisted UTC timestamps, conservatively capped by that launch's
   `max_eval_wall_s`, never double-billing already-recorded wall and preserving partial steps.
   Clock rollback/inconsistent timestamps or legacy records lacking P2 fields fall back to full
   remaining launch wall; corrupted ledger JSON/schema/counters fail closed with
   `BUDGET_LEDGER_CORRUPT` without resetting prior consumption. E1/E2/E3 share this implementation.
10. **Excluded material:** auxiliary stationkeeping/D_VIO controllers, manipulator-arm research, M4
    experiments, historical scripts/ledgers/checkpoints/replay buffers, private authorization tokens
    and the sealed held-out test matrix are intentionally not included.

## Reference results / boundary

Public reference metrics from the recorded single-seed lineage (seed=101, including one thermal-stop
resume) are in `training/reference_metrics.json` and summarized in `TRAINING.md` /
`TRAINING.zh-CN.md`. They are historical reference values, not results of a fresh GPU retrain.
320 N contact gate: all five mjlab holds peak 360–381 N (>320 N), PhysX holds 287–313 N, PhysX
contact-force gate 18/26 and overall pass 16/26; survival/localization/contact-safety are separate
claims. Paired CPU L2 claims follow `ERR-M3E3-CPU-01..04` (partial source/state-distribution
dependence only; legacy invalid slices suspended). Scope is DR=0, nominal COM and friction; EE_0.5m
is a virtual reference point, not measured manipulator end-effector. The sealed held-out test
matrix remains sealed/NOT_RUN, chassis qualification remains HOLD, and no hardware deployment
permission is granted. `main` contains this source candidate but v1.1.0 is not formally released
(no v1.1.0 tag/Release); CPU preflight/mock PASS is not a real GPU reproduction.
