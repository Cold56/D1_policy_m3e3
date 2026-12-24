# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 D1 Policy M3E-3 contributors
"""Frozen SHA-256 registry for policy weights, config, and D1 W0 robot assets."""
from __future__ import annotations

ACTOR_DEPLOY_SHA256: str = "cf28b56adeb8a78330e4967d961ed61735c8f5d70209eab9778ecd95c8bac12a"
CFG_SHA256: str = "05e98a2c3801ba9aedc5f17ff58ce3dce1ddeffb641cef7cf5c5fc34703dce9d"
FROZEN_ASSET_SHA256: dict[str, str] = {
    'assets/policy/actor_deploy_weights.pt': 'cf28b56adeb8a78330e4967d961ed61735c8f5d70209eab9778ecd95c8bac12a',
    'assets/policy/m3e3_dynamimic_comfix_wmv1_cfg.json': '05e98a2c3801ba9aedc5f17ff58ce3dce1ddeffb641cef7cf5c5fc34703dce9d',
    'assets/robot/isaaclab/d1_installed_dynamics_only.urdf': '225b636cc67cb640774896363c464443990eb6714c55a7e3b72334d3bc75958c',
    'assets/robot/isaaclab/dynamics/d1_installed_dynamics_only_usd/configuration/d1_installed_dynamics_only_base.usd': '47e1a81e39cd9d3d873637eec9b64dca231ad82eb65742fd59e731fbf8c8b2a5',
    'assets/robot/isaaclab/dynamics/d1_installed_dynamics_only_usd/configuration/d1_installed_dynamics_only_physics.usd': 'a5e1b7c62623bbb2c0d5c4cd709a4b0f09f7ab589baad68e59da64638c458ba4',
    'assets/robot/isaaclab/dynamics/d1_installed_dynamics_only_usd/configuration/d1_installed_dynamics_only_robot.usd': 'da99ae28ae12a65cfda10336ca7b5476a7a26ac353d07ffca6002184a2057c89',
    'assets/robot/isaaclab/dynamics/d1_installed_dynamics_only_usd/configuration/d1_installed_dynamics_only_sensor.usd': '6279b1bc88820eeb9cd770e5da51bb3e49283f98699ee91ee8d5b14ee19d6fea',
    'assets/robot/isaaclab/dynamics/d1_installed_dynamics_only_usd/d1_installed_dynamics_only.usd': '13c60968a13ccb3965a33e6bcc1bae51d2d8ac0f7e2624239abc34ffdbeb9bd7',
    'assets/robot/isaaclab/visual/d1_installed_full_visual_usd/configuration/d1_installed_full_visual_base.usd': 'd1dfb933ab112ede093b7d3110fc3cccbacc96c63b2401d2c8010981bae1b790',
    'assets/robot/isaaclab/visual/d1_installed_full_visual_usd/configuration/d1_installed_full_visual_physics.usd': 'fdc25fd56f890d2dd11fb4af039f65eb4d8ac8c56aae81551f3c0cd8fdb5e5aa',
    'assets/robot/isaaclab/visual/d1_installed_full_visual_usd/configuration/d1_installed_full_visual_robot.usd': 'da99ae28ae12a65cfda10336ca7b5476a7a26ac353d07ffca6002184a2057c89',
    'assets/robot/isaaclab/visual/d1_installed_full_visual_usd/configuration/d1_installed_full_visual_sensor.usd': '6279b1bc88820eeb9cd770e5da51bb3e49283f98699ee91ee8d5b14ee19d6fea',
    'assets/robot/isaaclab/visual/d1_installed_full_visual_usd/d1_installed_full_visual.usd': 'f2a00153b9f77ef44ff60e99e8f946225a91a634ff852b087d40be492e0f32d2',
    'assets/robot/mjlab/d1_w0_robot.xml': '5379e1276193f48f17adda251b2a49619ccb3d51c0b45d618c469f13aa2dc77a',
    'assets/robot/mjlab/d1h_meshes/L_calf.STL': 'e3389a611c0869b002c9ad6c92e5967367e585f31ce67887b47d95f85210599b',
    'assets/robot/mjlab/d1h_meshes/L_foot.STL': 'afc74ac83c9286f9d201d43dfc682195895a678464e5f8564763b071368d9eeb',
    'assets/robot/mjlab/d1h_meshes/L_hip.STL': '6bd4d237b585fce86dc97d0d6f52b10811588f9b9fe2b2de8a74763c33f41d90',
    'assets/robot/mjlab/d1h_meshes/L_thigh.STL': 'c804473b99df48fe293a7d37e89096313c5421ffbeb1b0141130bfb0ceb4b2ee',
    'assets/robot/mjlab/d1h_meshes/R_calf.STL': '71c9d33c49b3fcf0ce6aecee4f8407dc9872a1d6f8340705ac43df7154f7966b',
    'assets/robot/mjlab/d1h_meshes/R_foot.STL': '11f49126b3fec371ce1277556828a1517309347d777907b57567a50e807dba1f',
    'assets/robot/mjlab/d1h_meshes/R_hip.STL': '91751fa14272761ce4176cfb50cefde6397e43cd639ed5a5dc94d64d3b6f69d1',
    'assets/robot/mjlab/d1h_meshes/R_thigh.STL': '8d5e6772757f64cb691e8f595f914c5b3acf36295d59e3c1c72543f86302ce4b',
    'assets/robot/mjlab/d1h_meshes/base_link.STL': 'd13fd7d3a7924e988b957008617744c44de73fbb39b43f3483fbcda989efd92a',
    'assets/robot/mjlab/d1h_meshes/docking_Link.STL': 'afe9cfe3f8896ff3d53c8bb3b61e12727973705b21751b94c2e5148743072f2c',
    'assets/robot/mjlab/d1h_meshes/funtion_Link.STL': 'ff81ab5dda97f86c083e0410b0a836cfe438df045d25177cc7ac0215fe76fc9b',
}
