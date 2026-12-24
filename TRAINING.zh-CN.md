# 训练与评测复现指南 — `DynaMimic-D1 COMFix+WM-V1`（M3E-3）

本目录为冻结的 D1 轮足四足候选策略 **`DynaMimic-D1 COMFix+WM-V1`**（`M3E-3`，`random_scratch`，
`seed=101`，`1800` 次迭代，`1024` 并行环境）提供独立训练与同口径评测复现闭包。

> **本构建状态：** 这是**尚未正式发布的 v1.1.0 隔离构建候选**。本轮仅完成 CPU 预检、CPU 合成数据
> 联合训练回归（**不是物理仿真**）、评测 CPU 预检、静态发布卫生检查与 v1.0.0 部署兼容性核验。
> **全新完整 GPU 1,800 迭代重训与全新 GPU E1/E2/E3 评测均为 `NOT_RUN`**，需另行授权。
> CPU 预检/CPU mock 通过**不等于**完整 GPU 复现成功。历史参考指标来自已记录的 M3E-3 单种子运行，
> 保存在 `training/reference_metrics.json`，并非本包新跑出的结果。

English version: [TRAINING.md](TRAINING.md)。

---

## 1. 复现目标与冻结产物

| 项目 | 内容 |
| --- | --- |
| 候选名称 | `DynaMimic-D1 COMFix+WM-V1` |
| 阶段 | `M3E3_DYNAMIMIC_COMFIX_WMV1_1800` |
| 初始化 / 种子 / 迭代 | `random_scratch` / `101` / `1800` |
| 相对 `DynaMimic-D1 Vanilla-COMFix` 的唯一科学变量 | `wm.wmv1_add_vb_wb_loss: false → true`（直接 `v_b/w_b` MSE，分母 `/44.0`，零稀释） |
| 冻结配置 | `training/configs/d1_loco/sm_native_5d_m3e/m3e3_dynamimic_comfix_wmv1_cfg.json`（`sha256=05e98a2c3801ba9aedc5f17ff58ce3dce1ddeffb641cef7cf5c5fc34703dce9d`，与 `assets/policy/m3e3_dynamimic_comfix_wmv1_cfg.json` 字节一致） |
| 已记录合同 | `training/configs/d1_loco/sm_native_5d_m3e/m3e3_comfix_wmv1_contract.json`（`sha256=016608c8d703f83225c3886e930ae3a9355d8f66e3fb2cb151f12d019d02d1e6`；内嵌旧治理/授权字段仅作史料，独立入口不强制执行） |
| 冻结部署 Actor（参考） | `assets/policy/actor_deploy_weights.pt`（`sha256=cf28b56adeb8a78330e4967d961ed61735c8f5d70209eab9778ecd95c8bac12a`） |
| 历史最终 checkpoint（未随包发布） | `ckpt_iter_001800.pt`（`sha256=3acdcc7567eba6108fb913c219f85e8fc3fd66639f8c5d90d6e555c63b220487`） |
| Actor 接口 | 54D 本体感知 + 5D 命令 → 59D 输入（history=1）→ 16D 动作 |
| 时间尺度 | 物理 200 Hz（`sim_dt=0.005 s`），decimation=4，策略 50 Hz（`step_dt=0.02 s`） |

v1.0.0 部署面（`src/d1_policy_m3e3/`、`assets/`、`scripts/run_mjlab.sh`、`scripts/run_physx.sh`）与冻结
权重/配置保持兼容不变；训练闭包全部位于 `training/`。不依赖原私有科研仓库或任何本机绝对路径，
也不依赖额外安装的 `supermimic` / `supermimic_d1`（入口会把 `training/supermimic_d1/` 中的 vendored
副本置于 `sys.path` 最前）。

## 2. 内容与来源许可

`training/` 是从冻结 M3E-3 生产链路提取的最小依赖闭包：

```
training/
├── configs/d1_loco/sm_native_5d_m3e/   # 冻结 M3E-3 配置与已记录合同（精确字节）
├── scripts/d1_loco/
│   ├── sm_native_5d/                   # D1 接口、环境配置、奖励、native core、评测探针
│   ├── sm_native_5d_m3e/               # D1 动力学、COMFix、WM-V1 学习器、CUDA Graph 工程修复、
│   │                                   # 训练循环、独立启动入口、E1/E2/E3 评测入口
│   ├── pure_5d_p0/, pure_5d_v2/        # 精简后的 5D 同口径评测协议工具
│   └── sm2x_common.py
├── supermimic_d1/                      # vendored SuperMimic 核心与 D1 任务/机器人/奖励模块
├── third_party/dynamimic_official/     # 官方 DynaMimic 7 个逐字源码文件 + Apache-2.0 LICENSE
├── licenses/                           # DynaMimic / SuperMimic / mjlab Apache-2.0 许可文本
├── FROZEN_TRAIN_ASSETS.json            # 训练闭包 SHA-256 清单
├── reference_metrics.json              # 已记录单种子运行的公开参考指标
├── PROVENANCE.md                       # 文件哈希与全部路径/入口适配说明
└── THIRD_PARTY_NOTICES.md
```

- **官方 DynaMimic（Apache-2.0）：** 仓库 <https://github.com/AgibotTech/Dynamimic>，固定 commit
  `635a38501fbf0ee56e60ded9a1ee4f780cbbfa11`（tag `v1.0.0`），论文 arXiv:2611.32944v2。仅逐字复制
  7 个底层物理模块（`phys_backend/{matrix_ops,rotations,spd_solve,fixed_spd,tree_ops,neural_linear}.py`
  与 `learners/atomic_optimizer.py`），由 `_official_loader.py` 载入私有命名空间；精确 SHA-256 见
  `training/PROVENANCE.md`。
- **完整训练闭包：** D1 16-DoF 刚体动力学适配（`D1Dynamics`，NV=22，CRBA/RNEA，FP32 Cholesky 与
  隐式反向）、带固定轮端力矩臂 `(0.11, 0.11, 0.02)` 的接触力旋量模型、**COMFix**
  （`com_offset = raw_com - nominal_base_ipos`，消除名义质心重复计入）、**WM-V1** 直接速度监督、
  Actor/Critic/WM 联合训练、ReplayBuffer、优化器（fused capturable Adam + 隐藏层 MLP Muon）、指令
  采样、完整奖励/课程、双 CUDA Graph 工程修复、稀疏 200 Hz 遥测、checkpoint/恢复，以及独立
  E1/E2/E3 同口径评测器。
- **许可证：** 自有代码/文档与项目授权的 D1 机器人资产为 Apache-2.0；DynaMimic 与 SuperMimic 子集为
  Apache-2.0；mjlab 为 Apache-2.0（外部依赖，锁定 `HybridRobotics/mjlab_research` commit
  `379c55e88b1dec73f93943e524a879b2ebbf45c5`）。全部适配与哈希见 `training/PROVENANCE.md` 与
  `training/THIRD_PARTY_NOTICES.md`。
- **有意排除：** 不包含附加稳态保持/D_VIO 控制器、机械臂研究、M4 实验、历史无关脚本/账本/检查点/
  replay 数据、私有授权 token/Watchdog 守护进程或封存最终测试集。

## 3. 环境与依赖锁定

已记录训练/评测环境：**Python 3.13.15**、**torch 2.14.1+cu130**、**mjlab 1.6.0**
（`mjlab_research` commit `379c55e8…`）、**mujoco-core 4.0.1**、**mujoco-warp 4.0.1**、
**warp-lang 1.20.0+cu12**、**tensordict 0.15.6**、**scipy 1.18.1**、**triton 3.8.0**、
**rsl-rl-lib 5.5.2**、**glfw 2.11.0**、**imageio 2.38.2**、**pillow 13.0.0**。锁定文件：

- `environment/requirements-train.txt`（直接依赖精确版本）
- `environment/requirements-train.lock.txt`（已记录虚拟环境完整解析冻结）
- `environment/requirements-physx.txt`（Isaac Lab / PhysX 评测运行时，Python 3.11：torch 2.7.0、
  numpy 1.26.4、gymnasium 1.2.1，另需 NVIDIA Isaac Sim 5.1.0 / Isaac Lab 0.54.2）

示例安装（需要网络）：

```bash
PYTHON_BIN=/path/to/python3.13
"${PYTHON_BIN}" -m venv .venv-train
.venv-train/bin/python -m pip install -U pip
.venv-train/bin/python -m pip install -r environment/requirements-train.txt
```

**不要**额外安装 `supermimic` / `supermimic_d1` 覆盖 vendored 闭包；独立入口会自动前置 vendored 路径。
CPU 预检/mock 不需要 GPU，建议加上 `CUDA_VISIBLE_DEVICES=""`。`--live-gpu` 需要 NVIDIA CUDA GPU 与
兼容的 mjlab/warp 环境；E3（`eval_physx.py`）另需 Isaac Lab 0.54.2 / Isaac Sim 5.1.0 运行时。

## 4. 训练算法与完整闭环

### 4.1 模型与状态布局

| 组件 | 架构 / 设置 |
| --- | --- |
| 完整状态 | 45D：基座位置(3) + 基座四元数 wxyz(4) + 关节位置(16，Isaac 腿主序) + 基座世界系线速度(3) + 基座世界系角速度(3) + 关节速度(16) |
| 观测/上下文 | Actor 输入 54D 本体感知 + 5D 命令（共 59D，history=1）；WM sim context 4D `[foot_friction(1), base_com(3)]`；接触张量 4 子步 × 5 接触组（4 轮 + robot）× 13D = 260D |
| 世界模型动力学 | 官方 DynaMimic 拉格朗日物理 + D1 适配；动力学 MLP `1024→1024→1024`（LayerNorm/SiLU，零初始化残差头），残差广义力 NV=22（`res_scale=5.0`），`model_substeps=2`，`refresh_every=4`，`factor_once=true`，`cached_spd_backward=true`，严格 FP32 SPD 求解，关闭反向 BF16；接触损失权重 1.0，残差损失权重 0.001，接触力过滤上限 `phys_max_contact_force_bw=0.0` |
| COMFix | `com_offset = raw_com - nominal_base_ipos`（`com_offset_mode="delta_from_nominal_base_ipos"`）；名义上下文对应精确 `0.0` 偏移 |
| WM-V1 | 额外直接 `v_b/w_b` MSE，名义误差 `0.15 m/s` / `0.25 rad/s`，权重 `44.444444` / `16.0`，分母基础宽度 `44.0`（零稀释）；其余损失项不变 |
| Actor | `Native5DMultiEncoderAE`：速度编码器 MLP `5→2048→1024→512→256→32`（tanh 隐变量），解码器 `86→2048→1024→512→256→16`，输入/目标归一化 `min_std_floor=0.05`，冻结零维 `[9,13,17,21]`，在 SM 空间限幅后映射到 Isaac 顺序 |
| Critic | 51D 输入（`rep_state 42` + 命令 5 + sim_ctx 4）→ MLP `256→128→1` |
| 优化器 | 非隐藏参数用 fused capturable Adam（lr `2e-4`，betas `(0.9,0.999)`，policy beta2 `0.95`）；Sequential MLP 内部隐藏线性层用 Muon（`adjust_lr_fn="match_rms_adamw"`）；WM 启用 `AtomicOptimizerGroup` 快照/拒绝计数；梯度裁剪：WM max-norm 1.0，Actor max-norm 1.0 + value clip 0.1，Critic max-norm 1.0 |
| ReplayBuffer | 环形缓冲 `buffer_size=128` 步 × `1024` env（131,072 转移），字段 `{state, action 16, prev_action 16, command 5, terminated, truncated, sim_ctx 4, contact 260}`；采样连续因果窗口；仅被动高力遥测计数（不过滤） |

### 4.2 指令采样

固定 5D 指令包络：`vx ∈ [-0.40, 0.40] m/s`、`vy ∈ [-0.30, 0.30] m/s`（双向，超临界最小
`|vy|=0.12`）、`wz ∈ [-0.45, 0.45] rad/s`、`h ∈ [0.28, 0.45] m`、`pitch ∈ [-0.21, 0.21] rad`；
默认/初始参考高度 `0.35 m`；高度斜率 `0.04 m/s`、俯仰斜率 `0.16 rad/s`；重采样间隔 `4–7 s`；俯仰
单次门控 `p_exec = p_cmd · clip((h − 0.30)/0.10, 0, 1)` 仅应用一次。七类指令族占比：
`standing 0.15`、`single_vx 0.15`、`single_vy_bidir 0.25`、`single_wz 0.15`、`height_pitch 0.10`、
`stop_go_reversal 0.15`、`coupled_5d 0.05`。

### 4.3 环境、奖励、全部课程阶段、步数与种子

仿真器：mjlab 1.6.0 / MuJoCo Warp 4.0.1，`1024` 并行环境，单回合 `20 s`，`dr_level=0`（启动域随机化
关闭；名义摩擦 1.0、名义质心），4D `SimContext`。冻结奖励权重（`rewards.weights`，除注明外全程启用）：

`track_lin_vel_x 1.5`、`track_lin_vel_y 2.8`、`track_ang_vel 1.5`、`track_height 2.5`、
`track_pitch 1.5`、`orientation_target -1.0`、`lin_vel_z -1.5`、`ang_vel_xy -0.05`、
`action_rate -0.025`、`dof_pos_limits -10.0`、`stand_still_vel -1.5`、`posture_lr_symmetry -0.3`、
`posture_wheel_tilt -1.5`、`joint_torques_l2 -2e-5`、`joint_power -1e-4`、`alive_upright 2.5`、
`foot_stance_x -0.6`、`foot_stance_y -0.8`、`foot_excess_lift -0.6`、`stop_foot_settle -0.6`、
`wheel_kinematic_consistency -0.35`、`wheel_lat_scrub_proxy -0.25 × curriculum_scale`、
`wheel_action_saturation -0.25`、`stand_still_wheel_vel -0.45`、`leg_vel_l2 -5e-4`、
`foot_touchdown_vel 0.0`、`zero_cmd_axis_drift 0.0`。

**全部课程阶段（单次连续训练，无人工多阶段挑分支；仅允许故障/热保护优雅恢复）：**

| 迭代（1-based） | 阶段 / 行为 | 更新与课程 |
| --- | --- | --- |
| `1–15` | 环境/replay 预热填充（`warmup_steps=16`；写入观测/动作/接触并更新归一化） | 不执行 WM/Actor/Critic 优化器更新 |
| `16–19` | 预热更新迭代（`it >= 16`）；两个 `D1CapturedUpdate` 各做 `warmup=4` eager 步 | 每迭代 2 个 WM batch + 2 个 policy batch；侧向刮擦奖励 scale = `0.0` |
| `20` | WM 与 policy 学习器 CUDA Graph 捕获 + 首次 replay（双捕获；GC/Triton 内核保护） | 从此统计稳态捕获 replay |
| `21–22` | 稳态 replay 门禁窗口；在 iter 22 后执行（`required_pass_before_iter=22`，`min_consecutive_steady_replays=2`） | 要求已捕获图、连续 2 次稳态 replay、损失/梯度有限、VRAM < `6144 MiB`、轮端 `Fz` 负值比例检查；失败写入 `pre_long_training_gate_failure.json` + 紧急 checkpoint 并立即非零退出 |
| `23–500` | 长训练（纯 BASE 冻结奖励组）；侧向刮擦课程 scale 仍为 `0.0`（`<= start_iter=500`） | WM `2×1024×H8`、policy `2×1024×H12`、每迭代 40 次 critic minibatch；稀疏 200 Hz 遥测里程碑 `16`（iter 16–31）与 `450`（450–465） |
| `501–1099` | 侧向刮擦课程线性爬坡：`scale = (it − 500)/(1100 − 500)`，仅作用于 `wheel_lat_scrub_proxy` 权重 `-0.25` | 其余奖励不变；稀疏遥测里程碑 `900`（900–915） |
| `1100–1800` | 奖励 scale 满额 `1.0`，训练至 `1800` | 稀疏遥测里程碑 `1350`（1350–1365）与 `1800`（`>= max_iters`，窗口为 `1785–1800`）；里程碑 checkpoint `100/450/900/1350/1800`；每 `50` 迭代滚动 checkpoint（保留最新 2 个非里程碑）；里程碑保存被动诊断，`1800` 额外保存 FP32 SPD |

- **计划迭代/步数：** `1800` 迭代；每迭代 `1024` env 步 ⇒ **计划 1,843,200 训练 env 步**
  （`7,372,800` 物理子步 @ 200 Hz）；`3570` 次 WM 更新与 `3570` 次 Actor/Critic 更新
  （`2 × (1800 − 15)`）；`71,400` critic minibatch 步（`20 × 3570`）。合同硬上限：自动 env 步
  `1,960,000`、`3` 次 GPU 启动、单次 `750 s`、训练累计墙钟 `1050 s`、WM/Actor 更新 `3800`、critic
  MB 步 `76,000`、计算 VRAM 上限 `6144 MiB`。已记录运行因一次热恢复的保守重叠计费，实际消耗
  `1,893,376` env 步 / `3,668` 更新 / `73,360` critic MB 步。
- **遥测：** 训练 200 Hz 仅稀疏记录（里程碑 `[16, 450, 900, 1350, 1800]`，每窗口 `16` 迭代，
  每里程碑前 `16` env × `16` 迭代 × 4 子步；以条件包装挂在 `metrics_manager.compute_substep` 上，
  窗口外零额外开销）。
- **随机种子：** 训练默认 `101`（冷启动强制 `101`）；Python/NumPy/Torch CPU/CUDA 全部设种；评测
  26 场景套件种子为 `9001`/`9002`。
- **确定性：** 不宣称不同 GPU/驱动/CUDA 版本逐位可重复；恢复会恢复 RNG 状态，在 CPU mock 回归
  中逐位一致。

### 4.4 CUDA Graph 工程修复与 checkpoint/恢复

- 双 `D1CapturedUpdate`（`wm_learner`、`policy_learner`，`warmup=4`），带 GC 保护、安全 Triton 内核
  查找（`_safe_find_triton_compiled_kernels`）、捕获前预热设备驻留 `SM↔ISAAC` 置换索引缓存，且
  **禁止静默回退 eager**。`SteadyReplayTrackedCapture` 统计稳态 replay 并要求长训练前 `>=2` 次。
- Checkpoint schema `d1-sm-native-5d-m3e2-ckpt-v2`，临时文件 + `os.replace` 原子写：dynamics/actor/
  critic 权重、WM/actor/critic 优化器状态（Adam + Muon）、replay buffer 存储与遥测、归一化摘要、
  完整 RNG 状态（Python/NumPy/Torch CPU/CUDA）、侧向刮擦课程 scale、资源账本。`ENG-FIX-RESUME`
  恢复全部优化器/RNG/课程并标记 replay 接缝截断；恢复校验配置/合同 SHA-256、迭代 `>=21`、优化器
  slot/replay 字段完整性，以及 checkpoint SHA 与先前账本一致。
- 每 `50` 迭代滚动 checkpoint 保留最新 2 个非里程碑文件；里程碑 `100/450/900/1350/1800` 永久保留。
  优雅退出余量强制 `>=20 s`（默认 `--grace-exit-margin-s 25`，
  `safe_train_wall_s = min(max_train_wall_s, watchdog_wall_s − grace)`）；连续软冷却事件达到
  `max_consec_cooldowns=6` 时发送 `SIGTERM` 触发干净保存退出；命令行墙钟默认值保持
  `--max-train-wall-s 720`。

## 5. 命令

以下均在 `<repo-root>` 执行，`PY=/path/to/.venv-train/bin/python`（或使用
`environment/requirements-train.txt` 的等价环境）。CPU 检查请加 `CUDA_VISIBLE_DEVICES=""`（会断言
`"cuda_initialized": false`）。

### 5.1 CPU 预检与 CPU mock 回归（0 GPU、0 真实物理步）

```bash
# 训练预检：冻结清单/配置/合同、GraphDynamicsCOMFix、WM-V1 权重、名义 COM 偏移==0、
# 环境接触配置、捕获包装器（不初始化 GPU）
CUDA_VISIBLE_DEVICES="" "${PY}" training/scripts/d1_loco/sm_native_5d_m3e/run_m3e3_comfix_wmv1_graph_launch.py --dry-run-preflight

# CPU mock 联合 WM + Actor/Critic + 门禁 + 稀疏 200 Hz hook + RNG/课程恢复回归
# （合成 CPU 数据，不是物理仿真）
CUDA_VISIBLE_DEVICES="" "${PY}" training/scripts/d1_loco/sm_native_5d_m3e/run_m3e3_comfix_wmv1_graph_launch.py \
  --cpu-mock-train --out-dir runs/cpu_mock

# 全部 CPU 回归便捷入口（训练预检/mock + E1/E2/E3 预检）
CUDA_VISIBLE_DEVICES="" PYTHON_BIN="${PY}" bash training/verify_cpu.sh
```

### 5.2 从零完整 GPU 训练（本构建 `NOT_RUN`；需另行授权与 GPU）

```bash
"${PY}" training/scripts/d1_loco/sm_native_5d_m3e/run_m3e3_comfix_wmv1_graph_launch.py \
  --live-gpu --out-dir runs/m3e3_seed101 --seed 101 --max-train-wall-s 720 --run-post-train-diagnostics
```

- 输出位于 `runs/m3e3_seed101/`：`campaign_ledger.json`、`train_metrics.jsonl`、
  `pre_long_training_gate.json`、`checkpoints/ckpt_iter_*.pt`、`checkpoints/actor_deploy_weights.pt`、
  `m3e2_train_summary.json`、里程碑 200 Hz 遥测包、被动诊断、FP32 SPD JSON（以及启用的内置诊断）。
- 热/信号中断后的优雅恢复（checkpoint `iteration >= 21`，`--prior-ledger` 指向同次运行
  `campaign_ledger.json`，使用 `checkpoints/` 中最新非 emergency checkpoint）：

```bash
"${PY}" training/scripts/d1_loco/sm_native_5d_m3e/run_m3e3_comfix_wmv1_graph_launch.py \
  --live-gpu --out-dir runs/m3e3_seed101 \
  --resume runs/m3e3_seed101/checkpoints/ckpt_iter_000400.pt \
  --prior-ledger runs/m3e3_seed101/campaign_ledger.json \
  --max-train-wall-s 720 --max-consec-cooldowns 6
```

独立启动入口不拉起温控 watchdog 守护进程、不消费私有授权 token；使用者需自行负责 GPU 机器的外部
温控/功耗监管。合同中的预算上限、门禁时机与滚动 checkpoint 规则仍会 fail-closed 校验。

### 5.3 同口径评测（本构建 GPU 评测 `NOT_RUN`）

1. **E1 内置诊断**（`119,232` env 步 / `476,928` 子步；传感器可信度、200 Hz L2 16 场景、
   L3 FD 探针 H=1/4/8/12、L4 迁移、20 段原生视频/关键帧、被动诊断 + FP32 SPD 恢复）：

```bash
# CPU 预检（0 GPU）
CUDA_VISIBLE_DEVICES="" "${PY}" training/scripts/d1_loco/sm_native_5d_m3e/eval_builtin_diag.py \
  --checkpoint runs/m3e3_seed101/checkpoints/ckpt_iter_001800.pt --out-dir runs/eval_e1 --dry-run-preflight

# GPU 评测（mjlab 环境）
"${PY}" training/scripts/d1_loco/sm_native_5d_m3e/eval_builtin_diag.py \
  --checkpoint runs/m3e3_seed101/checkpoints/ckpt_iter_001800.pt \
  --train-summary runs/m3e3_seed101/m3e2_train_summary.json --out-dir runs/eval_e1 --max-eval-wall-s 180
```

2. **E2 mjlab 62 s 纯 BASE 驻停**（`5 × 3,100 = 15,500` env 步，有效窗口 `t=2.0 s → 62.0 s`）：

```bash
CUDA_VISIBLE_DEVICES="" "${PY}" training/scripts/d1_loco/sm_native_5d_m3e/eval_mjlab_holds.py \
  --out-dir runs/eval_e2 --dry-run-preflight
"${PY}" training/scripts/d1_loco/sm_native_5d_m3e/eval_mjlab_holds.py \
  --actor-deploy runs/m3e3_seed101/checkpoints/actor_deploy_weights.pt \
  --train-summary runs/m3e3_seed101/m3e2_train_summary.json \
  --out-dir runs/eval_e2 --max-eval-wall-s 150 [--render-keyframes]
```

3. **E3 PhysX 26 场景 + 62 s 驻停**（`14 × 8 × 250 = 28,000` + `8 × 3,100 = 24,800` =
   `52,800` env 步；需要 Isaac Lab 0.54.2 Python 3.11 环境）：

```bash
CUDA_VISIBLE_DEVICES="" /path/to/isaaclab-env/bin/python \
  training/scripts/d1_loco/sm_native_5d_m3e/eval_physx.py --out-dir runs/eval_e3 --dry-run-preflight
/path/to/isaaclab-env/bin/python training/scripts/d1_loco/sm_native_5d_m3e/eval_physx.py \
  --actor-deploy runs/m3e3_seed101/checkpoints/actor_deploy_weights.pt \
  --train-summary runs/m3e3_seed101/m3e2_train_summary.json \
  --out-dir runs/eval_e3 --max-eval-wall-s 180
```

独立评测说明（另见 `training/PROVENANCE.md`）：移除了私有账本/授权 token/Watchdog 门，改用配置/
Actor/checkpoint SHA-256 与严格 `GraphDynamicsCOMFix` state_dict 加载做溯源校验。E3 使用公开部署
PhysX play 环境（相同 USD/执行器/摩擦 1.0/59D 接口），采用精确 26 场景套件与 Pure-5D v2 门禁；
历史记录运行使用私有 `isaac_worker_v2` 包装器，因此独立 E3 的 GPU 等价性为 **NOT_RUN**，引用新
E3 数字前需先验证。所有评测均执行 0 次训练更新，且不触碰封存最终测试集。

## 6. 资源需求（已记录单种子参考运行）

参考硬件：NVIDIA GeForce RTX 5070 Ti Laptop GPU（总显存 12,227 MiB），笔记本 CPU 加线程上限
（`OMP/MKL/OPENBLAS/NUMEXPR/VECLIB/TORCHINDUCTOR=2`，torch 线程 2，interop 1）。

| 阶段 | 计划 / 上限 | 已记录参考消耗 | 计算 VRAM 峰值 |
| --- | --- | --- | ---: |
| 训练（1800 迭代，1024 env） | `1,843,200` 步；上限：`1,960,000` 步、单次 `750 s`、总计 `1050 s`、3 次启动 | 2 次启动：`0→400` 因 CPU 100 °C 在 `244.303 s` 热保护强停；从 400 恢复至 1800 用 `462.411 s`；watchdog 墙钟 `706.714 s`；`1,893,376` 步；`3,668` 次 WM/Actor 更新；`73,360` critic MB 步 | `2,906 MiB`（上限 `6,144 MiB`） |
| E1 内置诊断 | `119,232` 步 | `34.189 s` 墙钟 | `1,208 MiB` |
| E2 mjlab 驻停 | `15,500` 步 | `20.864 s` 墙钟 | `380 MiB` |
| E3 PhysX 26sc + 驻停 | `52,800` 步 | `108.512 s` 墙钟 | `2,493 MiB` |
| 评测合计 | 上限 `195,000` 步、`360 s` | `187,532` 步，`163.565 s` | `2,493 MiB` |

**预计耗时：** 在同等笔记本 GPU 上，一次干净的 1800 迭代训练约 `10–12 分钟`（已记录两次启动合计
`706.7 s`，包含优雅保存/开销），三项评测合计约 `3 分钟`（记录 `163.6 s`）。这些是单次运行观测，
不构成保证；速度高度依赖 GPU、CPU 温度与功耗上限。显存需求：计算 VRAM 合同上限 `6,144 MiB`，
已记录峰值低于 `3 GiB`，建议至少 `6 GiB` 可用显存（参考运行使用 12 GiB 显卡）；主机内存需容纳
`1024` env 的 replay buffer 与 checkpoint 保存（保存期间约数十 GiB 级别）。CPU 预检/mock 不需要
GPU，占用 `2 GiB` 以内内存，CPU mock 回归数秒完成。

## 7. 公开参考指标（已记录 M3E-3 seed=101 运行）

完整机器可读表在 `training/reference_metrics.json`。以下数值引用历史 M3E-3 正式报告
（`DynaMimic-D1 COMFix+WM-V1`，单种子，参考 Actor `cf28b56a…`，checkpoint `3acdcc75…`），
**并非**本独立包重新生成的结果。

### 7.1 双引擎 62 s 驻停（`t=2→62 s`；格式：`dxy_60s mm / dyaw_60s ° / EE_0.5m mm / tilt95 ° / fz_max N`）

| 引擎 | 工况 | M3E-3 | COMFix（对照） |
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

M3E-3 全部主/复制驻停均 100% 存活（`nonwheel_max = 0.0 N`）。

### 7.2 PhysX 26 场景与 `>320 N` 动态冲击（200 Hz）

| 指标 | M3C-v1 | COMFix | M3E-3 |
| --- | ---: | ---: | ---: |
| `pass_rate` | `0.462 (12/26)` | `0.538 (14/26)` | `0.615 (16/26)` |
| 安全性 / `fz≤320 N` 场景通过率 | `0.692 / 0.692` | `0.692 / 0.692` | `0.692 / 0.692` |
| 跌倒 / 非轮支撑 | `0 / 0` | `0 / 0` | `0 / 0` |
| `height_rmse_vs_eff_motion_m` | `0.00218` | `0.00120` | `0.00081` |
| `lean_body_p95_m` | `0.00295` | `0.00235` | `0.00245` |
| `>320 N` 事件（mjlab / 有效运动 s 事件率） | `1282 / 3.0094` | `1746 / 4.0986` | `1400 / 3.2864` |
| `>320 N` 事件（PhysX / 有效运动 s 事件率） | `325 / 3.3854` | `365 / 3.8021` | `315 / 3.2812` |
| 峰值 `Fz` N（mjlab / PhysX） | `799.2 / 1054.7` | `609.4 / 827.5` | `850.9 / 892.9` |

### 7.3 世界模型诊断（E1，M3E-3）

- 自身闭环 L2 RMSE `(v_b, w_b, q_j, dq_j)`：`H1/H4/H8/H12` 分别为
  `(0.00282, 0.01068, 0.00437, 0.31766)` / `(0.01119, 0.02359, 0.00840, 0.35625)` /
  `(0.01209, 0.04672, 0.01333, 0.38572)` / `(0.01689, 0.03320, 0.01256, 0.34582)`。
- L3 真实物理 FD `track_b1`（`eps=0.05`）H1 `(rg, wheel4, sj)` 从 COMFix
  `(0.5720, 0.1286, 0.9424)` 改善为 `(0.7906, 0.7349, 0.9683)`；在 `eps=0.005` 与
  `track_b2 H8/H12` 仍有下降权衡。
- L4 扰动迁移：各对照臂 `ascent_beats_descent=true`；M3E-3 `base_return 2.7562`、
  `wm_actor_grad_norm 0.9442`。
- 同状态配对 CPU 评测显示明显在轨分布适配（各自 WM 在自身状态集上占优）；详见
  `training/reference_metrics.json` 与根 `PROVENANCE.md`。

## 8. 已知局限与复现注意事项

- **尚未完成 GPU 复现：** 本构建仅验证 CPU 预检/mock/静态卫生。完整 1800 迭代 GPU 重训、
  本机 GPU 上的 CUDA Graph 捕获/稳态 replay、GPU E1/E2/E3 评测以及 E3 跨引擎 GPU 等价性均为
  **NOT_RUN**，需另行授权。
- **单种子（`101`）与单次记录运行：** 不宣称统计普适性或多种子置信区间；不同 GPU/CUDA/驱动可能
  产生数值差异。
- **`320 N` 门禁仍未全面通过：** mjlab 62 s 驻停峰值 `360–381 N`（高于 COMFix `218–230 N`），
  动态峰值达 `850.9 N`（mjlab）/ `892.9 N`（PhysX）；虽然事件率较 COMFix 下降 `19.8%` / `13.7%`。
  底盘资格保持 **HOLD**；不授予实机权限。
- **性能权衡：** `pitch ±10°` 驻停漂移双引擎均弱于 COMFix；L3 `eps=0.005` 与 `track_b2 H8/H12`
  `sj_cos` 下降；L2/WM 表现依赖状态分布。
- **训练异常：** 已记录运行在 launch 1 出现 CPU 100 °C 热保护强停（保守计费 449 迭代，从 iter 400
  干净恢复），并在 iter 1400→1410 出现瞬态 loss 尖峰，1540 恢复。独立启动入口依赖使用者外部温控
  监管；仅在外部监控写入 `cooldown_request.json` 时触发冷却保存，同时仍强制墙钟预算。
- **评测包装差异：** 独立 E3 使用部署 PhysX play 环境而非私有 `isaac_worker_v2` 包装器（USD/执行器/
  摩擦/59D 接口与协议门禁一致，但未在 GPU 上重新验证等价性）。E2 `--render-keyframes` 使用尽力而为
  的离屏渲染兼容 shim，可能 fail-soft；原生闭环视频/关键帧主要由 E1 提供。
- **封存集与实机：** 封存最终测试集未运行且不随包发布；实机运行 0 次；部署玩家中的 `320 N` 提示
  仅为信息提示。
- **打包边界：** 移除私有治理门后不再含私有授权 token、统一账本或 Watchdog 守护进程；使用者需自行
  提供资源/温控监管与授权。全部许可/溯源适配详见 `training/PROVENANCE.md`。
