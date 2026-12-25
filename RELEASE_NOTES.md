# Unreleased construction candidate — v1.1.0 training reproduction closure

Main contains the source candidate, but **v1.1.0 is not formally released** (no `v1.1.0` tag or
Release); v1.0.0 remains the current public release with its tag/Release preserved. This candidate
adds the isolated `training/` closure (official DynaMimic fixed-commit subset + license, D1
dynamics/COMFix/WM-V1, full reward/curriculum, joint training loop, CUDA Graph fixes,
checkpoint/resume, standalone E1/E2/E3 evaluation entries, bilingual
`TRAINING.md`/`TRAINING.zh-CN.md`, dependency locks and public reference metrics) without changing
the deployment runtime surface, frozen deploy actor/config or v1.0.0 public release assets.
Supervisor remediation R1-R6: E3 status/incremental accounting on completion/interruption/exception/
cleanup, script soft wall deadlines with cleanup reserves (external Watchdog hard stop remains
separate), public cumulative budget ledger (training/evaluation separated; full evaluation plan
187,532 <= 195,000 env steps), conservative hard-stop accounting and resume graph revalidation,
two-mode evaluation provenance (frozen public reference vs COMPLETED-summary-bound retrained), and
corrected bilingual claim boundaries (320 N, single seed=101 lineage, errata, scope, E3 wrapper GPU
equivalence NOT_RUN). CPU preflight, CPU mock regression, CPU remediation regression and evaluation
preflights pass; full GPU retrain/evaluation remain `NOT_RUN`; publication is pending authorization.
License remains Apache-2.0 (not MIT/MIT-NC).

Follow-up Supervisor P1/P2 reliability fix: training and E1/E2/E3 share the fail-closed
`frozen_contract.py` guard for the canonical contract path and SHA-256 (rejecting modified caps,
alternate same-content paths, `--contract` overrides and symlinks before CUDA/Isaac Lab/physics;
`cuda_initialized=false` fault-injection verified), and `repro_ledger.py` persists UTC
start/progress timestamps for unified abnormal-exit evaluation wall settlement (conservative and
capped by launch `max_eval_wall_s`, no double billing, partial steps preserved, clock-rollback and
legacy-ledger safe, corrupted ledger fail-closed). CPU training/deploy/manifest checks pass with the
new P1/P2 regression; full GPU retrain/evaluation and real GPU process-kill behavior remain
`NOT_RUN`; v1.1.0 is still not tagged or released.

# Release v1.0.0 — D1 Policy M3E-3 (DynaMimic-D1 COMFix+WM-V1)

This release publishes the standalone pure-BASE deployment package for the frozen D1
wheeled-quadruped policy `DynaMimic-D1 COMFix+WM-V1` (M3E-3, random_scratch, seed 101, u1800).

## Included

- Frozen deploy actor `actor_deploy_weights.pt` (22.9 MB, SHA-256 `cf28b56a…`) and its frozen
  config (`05e98a2c…`), normalization and standalone 59D→16D PyTorch actor wrapper.
- Exact 5D command, joint mapping, 50 Hz / 200 Hz timing, PD/action scales, limits and default pose.
- Minimal standalone mjlab (MuJoCo Warp) and Isaac Lab / PhysX interactive entries with CPU-only
  `--dry-run-preflight` checks, pure BASE keyboard controller, and >320 N informational alerts.
- D1 W0 MJCF + 11 STL visual meshes, dynamics URDF, dynamics USD, and full-visual USD layers with
  provenance and licenses.
- Pinned runtime profiles, install/verify scripts, bilingual README, provenance, third-party
  notices, golden parity test, release hygiene test, and full `SHA256SUMS.json`.

## Excluded by design

- No historical policies, full training checkpoints, critic, differentiable world model, optimizer,
  replay buffer, training framework, authorization tokens or credentials.
- No optional stationkeeping/outer-loop/wheel-lock controller and no auxiliary mode toggles.
- No local absolute paths or dependency on the original research repository.

## Verification

- CPU parity tests passed (Python 3.13/torch 2.14.1 and Python 3.11/torch 2.7.0).
- mjlab dry-run preflight passed; Isaac Lab/PhysX dry-run preflight passed (CPU-only).
- 25/25 packaged assets SHA-256 verified; release hygiene/checksum test passed.
- Full GPU interactive simulation was not re-run as part of packaging; use the provided entry
  points in a compatible simulator environment.

## Known limitations / safety

Simulation research candidate only; **320 N contact-force gate not passed globally**; chassis
qualification **HOLD**; 112-case held-out set sealed/not run; single seed (101); no real-hardware
deployment permission. See README and PROVENANCE for full trade-offs and boundaries.
