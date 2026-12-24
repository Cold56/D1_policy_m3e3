# Training closure third-party notices

| Component | Location | License | Notes |
| --- | --- | --- | --- |
| Official DynaMimic low-level physics subset | `training/third_party/dynamimic_official/` | Apache-2.0 | Verbatim files from `AgibotTech/Dynamimic` commit `635a38501fbf0ee56e60ded9a1ee4f780cbbfa11` (arXiv:2611.32944v2). License at `LICENSE` and `training/licenses/Dynamimic-LICENSE-Apache-2.0.txt`. |
| SuperMimic core subset | `training/supermimic_d1/supermimic/` | Apache-2.0 | Extracted subset from local D1 snapshot based on `sammyjan/supermimic_d1` commit `446f8c98265dfe9347def3887d84b8a4e92ba90c`; license at `training/licenses/SuperMimic-LICENSE-Apache-2.0.txt`. |
| D1 platform porting / COMFix / WM-V1 / training loop / evaluation protocol | `training/scripts/`, `training/supermimic_d1/src/`, `training/configs/` | Apache-2.0 | First-party code from this project; path/entry/governance adaptations documented in `training/PROVENANCE.md`. |
| mjlab | external dependency | Apache-2.0 | Pinned to `HybridRobotics/mjlab_research` commit `379c55e88b1dec73f93943e524a879b2ebbf45c5`, version `1.6.0`; license copy `training/licenses/mjlab-LICENSE-Apache-2.0.txt`. |
| MuJoCo / MuJoCo Warp / warp-lang / PyTorch / rsl-rl-lib / TensorDict / SciPy / Triton / IO libs | external dependencies | respective upstream licenses | Not vendored; pinned in `environment/requirements-train*.txt`. |
| Isaac Lab / Isaac Sim (E3 runtime) | external dependency | NVIDIA / BSD-3-Clause | Not vendored; see `environment/requirements-physx.txt` and NVIDIA distribution terms. |
| D1 robot model assets | `assets/robot/` | project-authorized Apache-2.0 | See root `THIRD_PARTY_NOTICES.md` and `PROVENANCE.md`. |
| Frozen deploy actor/config | `assets/policy/` | Apache-2.0 | Same frozen assets as v1.0.0; hashes unchanged. |

No private research ledgers, authorization tokens, credentials, personal data, full training
checkpoints, replay data, auxiliary stationkeeping code, manipulator research, or sealed final-test
cases are shipped.
