# Third-party notices and asset licenses

This package is a standalone deployment extract of the frozen `DynaMimic-D1 COMFix+WM-V1`
(M3E-3, u1800, seed 101) policy. Only the deployment actor, interface, runtime
entry points, and robot model assets required to run pure-BASE inference are included.

| Component | Location | License / status | Notes |
| --- | --- | --- | --- |
| First-party inference code, scripts, tests, docs | `src/`, `scripts/`, `tests/`, `*.md` | Apache-2.0 (`LICENSE`) | Original deployment code; no training framework or world-model code. |
| First-party policy weights | `assets/policy/actor_deploy_weights.pt` | Apache-2.0 | Trained from random scratch (seed 101, 1800 iters); no upstream pretrained weights. SHA-256 `cf28b56adeb8a78330e4967d961ed61735c8f5d70209eab9778ecd95c8bac12a`. |
| Frozen policy config | `assets/policy/m3e3_dynamimic_comfix_wmv1_cfg.json` | Apache-2.0 | Exact frozen training/deployment config SHA-256 `05e98a2c3801ba9aedc5f17ff58ce3dce1ddeffb641cef7cf5c5fc34703dce9d`; included for provenance and runtime command limits. |
| D1 W0 robot model and derived USD/URDF/MJCF/meshes | `assets/robot/` | Project-authorized Apache-2.0 distribution | Derived from the D1 robot description snapshots used by the DDT Lab research project (DDTRobot public D1 robot description repositories; the ROS `d1_description` package metadata had a `TODO: License declaration` placeholder and no separate license file at snapshot time). The project owner provides these D1 deployment assets for this release under Apache-2.0; verify independent redistribution rights if using outside this repository. No Unitree or other vendor SDK binaries are included. |
| DynaMimic methodology/reference | `licenses/Dynamimic-LICENSE-Apache-2.0.txt` | Apache-2.0 | Upstream repo https://github.com/AgibotTech/Dynamimic commit `635a38501fbf0ee56e60ded9a1ee4f780cbbfa11`; no upstream source code or pretrained weights are vendored. Paper: arXiv:2611.32944v2. |
| Isaac Lab adapter patterns | `licenses/IsaacLab-LICENSE-BSD-3-Clause.txt` | BSD-3-Clause | Minimal Isaac Lab environment/action configuration patterns; Isaac Sim/Isaac Lab runtime is an external dependency, not redistributed here. |
| mjlab / MuJoCo / PyTorch | external dependencies | Apache-2.0 / BSD-style | Not vendored; see `environment/README.md` and upstream licenses. |

Optional `training/` closure: official DynaMimic low-level subset (7 verbatim files, commit
`635a38501fbf0ee56e60ded9a1ee4f780cbbfa11`, Apache-2.0), SuperMimic core subset (Apache-2.0) and
first-party D1 training/evaluation code; mjlab is pinned as an external dependency to
`HybridRobotics/mjlab_research` commit `379c55e88b1dec73f93943e524a879b2ebbf45c5` (Apache-2.0).
See `training/THIRD_PARTY_NOTICES.md` and `training/PROVENANCE.md`.

No API credentials, authorization tokens, personal data, auxiliary stationkeeping controllers,
manipulator research, sealed final-test cases, or private training ledgers/records are included.
