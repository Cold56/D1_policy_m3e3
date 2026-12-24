# Provenance, training summary, and asset fingerprints

## Candidate identity

| Field | Value |
| --- | --- |
| Candidate | `DynaMimic-D1 COMFix+WM-V1` (`M3E-3`) |
| Stage | `M3E3_DYNAMIMIC_COMFIX_WMV1_1800` |
| Initialization | `random_scratch` (no checkpoint / teacher / legacy WM) |
| Seed / iterations | `101` / `1800` |
| Sole scientific variable | `wm.wmv1_add_vb_wb_loss: false → true` (direct `v_b/w_b` additive supervision over `44.0`, 0% base-loss dilution) |
| Parent baseline | frozen `DynaMimic-D1 Vanilla-COMFix` (`COMFix` = nominal center-of-mass double-count fix) |
| Deploy actor SHA-256 | `cf28b56adeb8a78330e4967d961ed61735c8f5d70209eab9778ecd95c8bac12a` |
| Frozen config SHA-256 | `05e98a2c3801ba9aedc5f17ff58ce3dce1ddeffb641cef7cf5c5fc34703dce9d` |
| Full final training checkpoint | SHA-256 `3acdcc7567eba6108fb913c219f85e8fc3fd66639f8c5d90d6e555c63b220487` (**not shipped**) |

Training/evaluation resources recorded by the research report (not needed for inference):
2/3 training launches used, 1,893,376/1,960,000 environment steps, 3,668/3,800 WM+actor updates,
706.714/1,050.0 s training watchdog wall; 3/3 evaluation launches, 187,532/195,000 steps,
163.565/360.0 s; combined 2,080,908/2,155,000 steps (8,323,632 physics substeps), 870.279/1,410.0 s
watchdog wall, 0 hardware runs. First training launch ended with thermal emergency stop (`-9`, CPU
100 °C) and resumed cleanly from the iter-400 update; all evidence is retained in the private
research backup, not in this deployment repository.

## DynaMimic upstream reference

- Title: *DynaMimic: A Physics-Informed World Model for Humanoid Motion Tracking*
- Authors: Chaoyue Xing, Linyi Huang, Yiting He, Yixuan Yin, Siqi Hou, Yi Zhang, Liyuan Pan,
  Miaomiao Liu, Daqi Liu (as listed in the archived preprint metadata)
- Preprint: arXiv:2611.32944v2
- Repository: <https://github.com/AgibotTech/Dynamimic>
- Pinned commit: `635a38501fbf0ee56e60ded9a1ee4f780cbbfa11` (tag `v1.0.0`, 2026-12-15)
- License: Apache-2.0 (`licenses/Dynamimic-LICENSE-Apache-2.0.txt`)
- Upstream pretrained weights/datasets included: **none**; D1 adapted training used random scratch.

### D1 COMFix+WM-V1 adaptation contributions

1. **D1 16-DoF wheeled-quadruped contract:** 54D proprio + 5D command -> 16D action deployment layout,
   explicit Isaac leg-major / SM leg-then-wheel joint permutations, W0 PD and wheel-torque laws,
   200 Hz physics / 50 Hz policy, default pose, action scales/clips and command ranges.
2. **COMFix:** removes the nominal center-of-mass double-counting defect in the parent D1 graph
   dynamics baseline, verified by paired CPU/GPU diagnostics.
3. **WM-V1:** adds direct additive `v_b/w_b` MSE supervision (`mse_vb * (1/0.15²) * 3/44 +
   mse_wb * (1/0.25²) * 3/44`) without diluting the base loss; single-variable ablation against the
   frozen COMFix baseline, preserving all physics, rewards, actuators and command contracts.
4. **Deployment extraction:** pure-PyTorch actor/normalizer reconstruction from the 44-tensor deploy
   payload, verified bit-for-bit against the original export adapter on 8 deterministic probe cases
   (max abs difference `1.1e-6`, within float32 tolerance) and 59D↔54D+5D roundtrip invariants.

## Evaluation summary (from the M3E-3 research report)

- **PhysX 26-scenario pass rate:** `M3C-v1 12/26 (0.462) -> COMFix 14/26 (0.538) -> M3E-3 16/26
  (0.615)`; `0` falls, `0` non-wheel support; `fz ≤ 320 N` scenarios `18/26 (0.692)` unchanged;
  height RMSE vs effective motion `0.00081 m` (COMFix `0.00120 m`).
- **Dual-engine 62 s holds:** all five hold conditions survived in both engines (100%, including
  pitch ±10°); mjlab `height_hi` drift fell `3871.97 → 60.90 mm` (-98.4%), PhysX `height_hi`
  `247.48 → 66.72 mm` (-73.0%), PhysX `stand` `248.96 → 6.39 mm`; **trade-off:** pitch ±10° drift
  increased vs COMFix and mjlab hold peak `Fz` rose to `360–381 N` (COMFix 218–230 N).
- **>320 N dynamic shocks:** event rate reduced vs COMFix by 19.8% (mjlab) / 13.7% (PhysX), while
  peak `Fz` remained high (`850.9 N` mjlab, `892.9 N` PhysX); the hard 320 N gate remains **not
  passed**.
- **World-model diagnostics:** own closed-loop multi-step velocity prediction improved at H1/H8/H12,
  and L3 finite-difference action-gradient alignment improved at `eps=0.05` `wheel4_cos`
  (`0.1286 → 0.7349`), with paired same-state CPU evaluation showing on-policy distribution
  adaptation and `eps=0.005` / `track_b2` trade-offs.
- **Independent review:** Astra independent research review and M4-0 closeout (`INCONCLUSIVE /
  STOP`) are separate from this deployment package; no promotion beyond the frozen candidate is
  claimed. Single seed, 112 held-out sealed, 320 N unmet, chassis HOLD.

## Robot model asset provenance

- **mjlab MJCF:** `assets/robot/mjlab/d1_w0_robot.xml` SHA-256
  `5379e1276193f48f17adda251b2a49619ccb3d51c0b45d618c469f13aa2dc77a`, with 11 STL meshes in
  `assets/robot/mjlab/d1h_meshes/` (total mass 48.146843 kg, 16 actuated DoF, gyro `trunk_gyro`).
  MJCF derives from the D1 robot description snapshot and was real-aligned for W0 physics; its
  physical XML matches the frozen W0 MJCF hash used by the training/evaluation pipeline.
- **Isaac Lab dynamics URDF:** `assets/robot/isaaclab/d1_installed_dynamics_only.urdf` SHA-256
  `225b636cc67cb640774896363c464443990eb6714c55a7e3b72334d3bc75958c`.
- **Isaac Lab dynamics USD:** `assets/robot/isaaclab/dynamics/d1_installed_dynamics_only_usd/`
  root `d1_installed_dynamics_only.usd` SHA-256
  `13c60968a13ccb3965a33e6bcc1bae51d2d8ac0f7e2624239abc34ffdbeb9bd7`, with its four relative
  `configuration/*.usd` layers. Used for `--usd-mode dynamics`.
- **Isaac Lab full-visual USD:** `assets/robot/isaaclab/visual/d1_installed_full_visual_usd/`
  root `d1_installed_full_visual.usd` SHA-256
  `f2a00153b9f77ef44ff60e99e8f946225a91a634ff852b087d40be492e0f32d2`, with its four relative
  `configuration/*.usd` layers (29 MB embedded STL visual base). Used by default for
  `--usd-mode visual`.
- No absolute paths are embedded in the USD layers or the dynamics URDF. Config YAML cache files
  containing local build paths were intentionally excluded.

## License provenance and third-party policy

See `THIRD_PARTY_NOTICES.md` and `licenses/`. First-party code/weights/docs and the project-authorized
D1 deployment robot assets are released under Apache-2.0. DynaMimic is Apache-2.0; Isaac Lab adapter
patterns are BSD-3-Clause; mjlab/MuJoCo/PyTorch and NVIDIA Isaac Sim/Lab are external runtime
dependencies and are not vendored. No Unitree SDK, vendor binaries, credentials, tokens, or personal
data are included.

## Standalone training reproduction closure (v1.1.0 candidate, unreleased)

The optional `training/` directory adds a portable training + same-protocol evaluation closure for
this exact frozen target (`random_scratch`, seed 101, 1800 iters, config SHA-256 `05e98a2c…`):
verbatim official DynaMimic physics subset (`AgibotTech/Dynamimic` commit `635a3850…`, Apache-2.0),
D1 16-DoF dynamics port, COMFix, WM-V1, full rewards/curriculum, Actor/Critic/WM joint learners,
dual CUDA Graph fixes, checkpoint/resume, standalone E1/E2/E3 evaluation entries, bilingual
`TRAINING.md`/`TRAINING.zh-CN.md`, dependency locks (`environment/requirements-train*.txt`), and
public reference metrics (`training/reference_metrics.json`). Detailed file hashes and every
path/entry/private-governance adaptation are documented in `training/PROVENANCE.md` and
`training/THIRD_PARTY_NOTICES.md`. The deployment runtime (`src/d1_policy_m3e3/`, `assets/`, runtime
scripts) and frozen weights/config remain unchanged. Construction-round verification: CPU preflight,
CPU mock regression, evaluation preflights, static hygiene and manifest checks passed; full GPU
retrain, CUDA Graph capture and fresh GPU evaluation are `NOT_RUN` (0 GPU / 0 training / 0 new
simulation); v1.1.0 is not published.

## Packaging verification record

Performed during this release build (0 GPU, 0 training, 0 new simulator runs):

1. All 25 packaged assets verified against embedded SHA-256 registry.
2. Standalone actor output matched the original training-time export adapter on 8 golden cases under
   both Python 3.13 / torch 2.14.1 and Python 3.11 / torch 2.7.0.
3. 59D↔54D+5D roundtrip, joint permutation, action clipping, PD/wheel torque laws, command
   controller/focus-loss/pitch-gating semantics, telemetry >320 N alerts passed CPU tests.
4. mjlab CPU preflight passed: MJCF compiled with MuJoCo 4.0.1 (`nq=23, nv=22, nu=16`,
   mass `48.146843 kg`), env config built without CUDA initialization, 25 assets verified.
5. Isaac Lab / PhysX CPU preflight passed without importing Kit/pxr or launching the app; URDF has
   all 16 policy joints, both USD graphs present and hash verified, actor parity passed.
6. Full interactive GPU simulation was **not** executed in this packaging verification; the
   operator must run the provided entries in a suitable simulator environment.
