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

`training/scripts/d1_loco/sm_native_5d_m3e/repro_ledger.py` 提供独立累计预算账本
（默认 `runs/m3e3_repro_budget_ledger.json`，仅 live 运行创建）与共享脚本软墙钟预算工具。
`frozen_contract.py` 是训练与 E1/E2/E3 共用的唯一 fail-closed 合同加载器：仅接受仓库内规范路径
`training/configs/d1_loco/sm_native_5d_m3e/m3e3_comfix_wmv1_contract.json` 及其精确 SHA-256
`016608c8d703f83225c3886e930ae3a9355d8f66e3fb2cb151f12d019d02d1e6`；`--contract` 改路径、修改预算上限、
同内容但不同路径的文件及符号链接均在 CUDA 初始化、Isaac Lab 启动或物理步进之前以 `CONTRACT_BLOCKED`
拒绝。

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
- **恢复后新进程 Graph 兼容性复核：** 恢复运行绝不继承上一进程的门禁状态。`run_m3e2_train.py`
  会重置恢复门禁状态，等待**新进程**两个 `D1CapturedUpdate` 捕获完成且连续稳态 replay `>=2`
  （`resume_graph_gate_ready`），再以 `require_captured=True` 执行完整门禁并写入
  `resume_graph_gate.json`（失败写 `resume_graph_gate_failure.json`）。12 个恢复迭代内未完成验证即
  fail-closed；验证前禁止写入滚动/里程碑 checkpoint；恢复起点剩余不足 7 迭代（`1800 - start < 7`）
  被拒绝。
- **累计训练账本与硬停记账：** 训练、E1、E2、E3 共享一个文件锁账本（默认
  `runs/m3e3_repro_budget_ledger.json`；仅可用 `--budget-ledger` 覆盖，但同一授权轮次必须使用同一账本）。
  训练与评测桶严格分离、不交叉借用。每次训练启动即计入 `gpu_launches`，GPU 启动前校验累计上限；
  进度、checkpoint SHA-256/迭代/配置/合同/运行目录绑定及当前墙钟增量持久化。恢复要求 checkpoint
  SHA 与迭代匹配账本绑定的最新 checkpoint、使用原 out-dir、且配置/合同/阶段谱系一致。若启动被硬停
  未 finalize，下一次账本访问按保守规则结算：已完成进度 + **1 个不确定迭代**的环境步/更新，以及
  墙钟 = 最后记录墙钟 + `max(1 s, 2 × 上次迭代耗时)`（不超过该启动墙钟上限）。优雅失败按
  `campaign_ledger.json` 实际增量结算；无可用增量时回退到同一保守计费。
- **冻结合同不可覆盖：** 所有公开训练/E1/E2/E3 入口在 CUDA 初始化、Isaac Lab 启动或任何物理步进前
  调用统一的 `frozen_contract.load_verified_contract()`。必须使用上方规范路径与全文件 SHA-256；
  不允许通过 `--contract` 改路径、修改预算上限、将同字节文件复制到其他路径或使用符号链接绕过。任意
  不匹配均 fail-closed，输出 `CONTRACT_BLOCKED` 并以非零退出；合法 CPU 预检仍保留。
- **评测异常退出墙钟记账（P2）：** 正常评测过程由 `EvalRunAccounting` 使用进程内 monotonic 时钟；
  `begin_eval_launch()` 同时持久化 UTC ISO 启动时间与数值 epoch（`started_at_utc` /
  `started_epoch_s`），每次进度记录同时持久化 UTC 进度时间与 monotonic 墙钟。若 E1/E2/E3 未经
  finalize 异常退出（Isaac Lab 初始化中、CUDA 启动中、已执行部分物理步后，或最后一次进度记录后
  被硬终止），下一次评测启动预留会依据持久化 UTC 时间戳结算被遗弃的启动，按该启动的
  `max_eval_wall_s` 封顶保守计入墙钟；已记账墙钟绝不重复计费，已消耗步数保留，且结算会先于新上限
  检查持久化。时钟回拨/时间戳不一致或缺少 P2 字段的旧版活动记录会回退为按该启动剩余
  `max_eval_wall_s` 全额计费（绝不因此少记）；账本 JSON、schema 或计数器损坏时以
  `BUDGET_LEDGER_CORRUPT` fail-closed，绝不静默清零。E1/E2/E3 共用同一实现。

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
  --live-gpu --out-dir runs/m3e3_seed101 --seed 101 --max-train-wall-s 720
```

- **默认按阶段分开执行：** 训练 -> E1 -> E2 -> E3。公开启动入口**不提供**训练进程内 E1 诊断参数
  （传 `--run-post-train-diagnostics` 会作为未知参数被拒绝），避免重复执行 E1。评测（`E1` 119,232
  + `E2` 15,500 + `E3` 52,800 = **187,532 env 步**）单独在累计评测上限 **195,000 env 步**
  （3 次 GPU 启动、360 s）内执行。
- 输出位于 `runs/m3e3_seed101/`：`campaign_ledger.json`、`train_metrics.jsonl`、
  `pre_long_training_gate.json`、`checkpoints/ckpt_iter_*.pt`、`checkpoints/actor_deploy_weights.pt`、
  `m3e2_train_summary.json`、里程碑 200 Hz 遥测包、被动诊断、FP32 SPD JSON；恢复时另写
  `resume_graph_gate.json`。
- 热/信号中断后的优雅恢复（必须使用原 out-dir；checkpoint 必须是累计账本绑定的最新非 emergency
  checkpoint，`21 <= iteration <= 1793`；`--prior-ledger` 已弃用，仅可指向
  `<out-dir>/campaign_ledger.json`）：

```bash
"${PY}" training/scripts/d1_loco/sm_native_5d_m3e/run_m3e3_comfix_wmv1_graph_launch.py \
  --live-gpu --out-dir runs/m3e3_seed101 \
  --resume runs/m3e3_seed101/checkpoints/ckpt_iter_000400.pt \
  --max-train-wall-s 720 --max-consec-cooldowns 6
```

独立启动入口不拉起温控 watchdog 守护进程、不消费私有授权 token；使用者需自行负责 GPU 机器的外部
温控/功耗监管。脚本墙钟上限是**带清理裕度的软截止**，并非外部 Watchdog 硬停实现。合同中的预算上限、
门禁时机、滚动 checkpoint 规则与硬停保守记账均 fail-closed 校验。更换新 out-dir 重启仍使用同一累计
账本；禁止通过更换/删除账本规避记账，失败启动消耗计入同一训练或评测桶。

### 5.3 同口径评测（本构建 GPU 评测 `NOT_RUN`）

1. **E1 内置诊断**（`119,232` env 步 / `476,928` 子步；传感器可信度、200 Hz L2 16 场景、
   L3 FD 探针 H=1/4/8/12、L4 迁移、20 段原生视频/关键帧、被动诊断 + FP32 SPD 恢复）：

```bash
# CPU 预检（0 GPU；重训模式绑定 summary + 最终 checkpoint + 配置）
CUDA_VISIBLE_DEVICES="" "${PY}" training/scripts/d1_loco/sm_native_5d_m3e/eval_builtin_diag.py \
  --checkpoint runs/m3e3_seed101/checkpoints/ckpt_iter_001800.pt \
  --train-summary runs/m3e3_seed101/m3e2_train_summary.json \
  --out-dir runs/eval_e1 --dry-run-preflight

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
  --checkpoint runs/m3e3_seed101/checkpoints/ckpt_iter_001800.pt \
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
  --checkpoint runs/m3e3_seed101/checkpoints/ckpt_iter_001800.pt \
  --out-dir runs/eval_e3 --max-eval-wall-s 180
```

独立评测说明（另见 `training/PROVENANCE.md`）：移除了私有账本/授权 token/Watchdog 门，改用配置/
Actor/checkpoint SHA-256 与严格 `GraphDynamicsCOMFix` state_dict 加载做溯源校验。**明确区分两种
溯源模式：**（1）历史公网 v1.0.0 冻结参考评测（无 `--train-summary`）要求固定公网 Actor SHA
`cf28b56a…`，E1/E2/E3 若提供 checkpoint 还须匹配固定参考 checkpoint SHA `3acdcc75…`；（2）独立
重训评测（`--train-summary` + `--checkpoint`）绑定 `COMPLETE` 训练记录（`last_iter=1800`、`seed=101`、
`stage`、`random_scratch`、配置/合同 SHA）、最终 checkpoint SHA 与导出 Actor SHA；**不要求**重训
权重与历史参考逐字节一致，并输出 `reference_metrics_applicable=false`。checkpoint 在 `torch.load`
之前先完成 SHA/溯源校验。

所有评测入口在启动前从共享累计评测账本计费（`--budget-ledger`）：计划 119,232 + 15,500 + 52,800 =
187,532 env 步（上限 195,000、3 次 GPU 启动、360 s），重复执行 E1 或更换 `--out-dir` 均无法绕过；
失败/中断阶段已实际消耗的环境步/子步/墙钟增量保留在账本中。各入口还会在 CUDA/Isaac Lab 初始化前
核验冻结规范合同路径/SHA-256；异常终止的评测启动会在下一次评测启动预留时按持久化 UTC 启动/进度
时间保守结算（按该启动 `max_eval_wall_s` 封顶，详见 §4.4）。E3 在正常完成（`COMPLETE`）、墙钟中断、
异常退出与清理路径均保留已消耗步数与最终状态；E1/E2/E3 的 `--max-eval-wall-s` 实现为脚本软截止，
分别在预算前预留 10 s（E1/E2）或 12 s（E3）清理裕度；这不是外部 Watchdog 硬停保护。E3 使用公开部署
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

M3E-3 全部主/复制驻停均 100% 存活（`nonwheel_max = 0.0 N`）。存活（`nw_max=0.0 N`）、定位精度
（`dxy/EE_0.5m`）与接触安全资格是**分开的声明**：**全部 5 个 mjlab 驻停**瞬时峰值
`Fz = 360–381 N > 320 N`（COMFix 218–230 N）；PhysX 驻停峰值为 `287–313 N`（≤320 N）。`EE_0.5m`
为**虚拟参考点指标**，不是机械臂末端实测。适用范围为 `DR=0`、名义质心与名义摩擦 1.0；不宣称复杂
地形、携臂或实机泛化。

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

相对 COMFix，动态 `>320 N` 事件率下降 `19.8%`（mjlab）/ `13.7%`（PhysX），但峰值 `Fz`
**上升 `39.6%` / `7.9%`**。PhysX 接触力门禁通过 `18/26`、综合通过 `16/26`；零跌倒/无非轮支撑与
未通过接触力门禁是彼此独立的结论。

### 7.3 世界模型诊断（E1，M3E-3）

- 自身闭环 L2 RMSE `(v_b, w_b, q_j, dq_j)`：`H1/H4/H8/H12` 分别为
  `(0.00282, 0.01068, 0.00437, 0.31766)` / `(0.01119, 0.02359, 0.00840, 0.35625)` /
  `(0.01209, 0.04672, 0.01333, 0.38572)` / `(0.01689, 0.03320, 0.01256, 0.34582)`。
- L3 真实物理有限差分证据是**尺度、轨道、时域与指标特异**的（两个策略各自策略特定的比较，并非
  共享同一物理 FD）：`eps=0.05` 下 `track_b1` H1 `rg_cos 0.5720→0.7906`、`wheel4_cos
  0.1286→0.7349` 改善，但 `track_a` H1/H4 的 `rg_cos`/`wheel4_cos` 更低；`eps=0.005` 下
  `track_b1` H1/H4/H8 `wheel4_cos` 更低（`0.7378/0.7105/0.6722` vs `0.9248/0.9068/0.8827`）而
  H12 更高（`0.7955` vs `0.7081`），`rg_cos` 在 H1/H4 更低、H8/H12 更高，`sj_cos` 仅在 H8 更低。
  `track_b2`（`eps=0.05`）H8/H12 `sj_cos` 更低（`0.5194→0.0745`、`0.3972→0.1976`），H8/H12
  `wheel4_cos` 与 H12 `rg_cos` 也更低。不宣称全局梯度可信度提升。
- L4 扰动迁移：各对照臂 `ascent_beats_descent=true`；M3E-3 `base_return 2.7562`、
  `wm_actor_grad_norm 0.9442`。
- **勘误后的配对 CPU 表述：** 按 `ERR-M3E3-CPU-01..04`，旧配对 CPU 的轮动作切片
  （`[3,7,11,15]`）、`z/v_b` 列号、`key4` 行号与场景指令/折扣读法均无效并暂停引用。修正证据仅支持
  **部分来源/状态分布依赖性**：在 Set A 上 COMFix 的 `w_b` 全时域更好、`v_b` 仅 H4 更好；在 Set B
  上 M3E-3 的 `v_b` 与 `w_b` 全时域更好。“各自 WM 在自身状态集上占优/全面领先”的旧概括撤回；
  不包含 M4 实验代码或未发表材料。

## 8. 已知局限与复现注意事项

- **尚未完成 GPU 复现：** 仅执行 CPU 预检/CPU mock/静态卫生。完整 1800 迭代 GPU 重训、本机 GPU
  上新进程 CUDA Graph 捕获与稳态 replay、GPU E1/E2/E3 评测以及 E3 跨引擎 GPU 等价性均为
  **NOT_RUN**。CPU mock/preflight `PASS` 不等于真实 GPU 复现成功。`main` 已公开源码但
  **v1.1.0 尚未正式发布**（未打 `v1.1.0` tag/Release）。
- **单条训练谱系 / 单种子：** 仅 `seed=101` 单条训练谱系，包含一次热保护强停后的恢复（launch 1
  强停，从 iter 400 恢复）——不宣称多种子置信区间或统计普适性；不同 GPU/CUDA/驱动可能产生数值
  差异（不将其描述为未经证实的“小差异”）。
- **`320 N` 接触门禁仍未通过：** mjlab **全部 5 个 62 s 驻停**峰值 `Fz = 360–381 N`（>320 N；
  COMFix 218–230 N）；PhysX 驻停峰值为 `287–313 N`。动态 `>320 N` 事件率较 COMFix 下降 `19.8%`
  （mjlab）/ `13.7%`（PhysX），但峰值 `Fz` 上升 `39.6%`（609.4→850.9 N）/ `7.9%`
  （827.5→892.9 N）。PhysX 接触力门禁 `18/26`、综合通过 `16/26`；存活（`nonwheel_max=0.0 N`）、
  定位精度与接触安全资格必须分开报告。底盘资格保持 **HOLD**；不授予实机权限。
- **性能权衡：** `pitch ±10°` 驻停漂移双引擎均弱于 COMFix；L3 退化仅限 §7.3 所列特定尺度/轨道/
  时域/指标（`eps=0.005 track_b1 wheel4_cos` H1/H4/H8、`rg_cos` H1/H4、`sj_cos` H8；
  `track_b2 eps=0.05` H8/H12 `sj_cos`/`wheel4_cos`、H12 `rg_cos`）；配对 CPU L2 证据仅支持部分
  状态分布依赖性（见勘误说明）。
- **训练异常与温度边界：** 已记录运行 launch 1 出现 CPU 100 °C 紧急护停（保守计费 449 迭代，从
  iter 400 干净恢复）——该温度为紧急护停事件，**不是推荐工作温度**；iter 1400→1410 出现瞬态
  loss 尖峰，1540 恢复。独立启动入口依赖使用者外部温控监管；墙钟上限是带清理裕度的脚本软截止，
  仅在外部监控写入 `cooldown_request.json` 时触发冷却优雅保存；脚本本身不实现外部 Watchdog 硬停。
- **评测包装差异：** 独立 E3 使用公开部署 PhysX play 环境而非私有 `isaac_worker_v2` 包装器
  （USD/执行器/摩擦 1.0/59D 接口与协议门禁一致，但 GPU 等价性仍为 **NOT_RUN**）。E2
  `--render-keyframes` 使用尽力而为的离屏渲染兼容 shim，可能 fail-soft；原生闭环视频/关键帧主要
  由 E1 提供。
- **适用范围与指标语义：** 结果仅适用于 `DR=0`、名义质心与名义摩擦条件；`EE_0.5m` 是虚拟参考点
  指标，不是机械臂末端实测；不宣称复杂地形、携臂或实机泛化。部署玩家中的 `320 N` 提示仅为信息提示。
- **封存集与实机：** 封存最终测试集未运行且不随包发布；实机运行 0 次。
- **治理/溯源边界：** 移除私有授权 token、私有账本与 Watchdog 守护进程依赖，替换为公开累计
  `repro_ledger` 与显式溯源模式；使用者需自行提供资源/温控监管与授权。评测必须区分历史公网冻结
  参考产物（Actor `cf28b56a…` / checkpoint `3acdcc75…`）与绑定 `COMPLETE` 训练记录 + 最终
  checkpoint + 导出 Actor 的重训产物；不要求重训权重与参考逐字节一致。全部许可/溯源适配详见
  `training/PROVENANCE.md`。
- **可靠性保护的验证边界：** 冻结合同拒绝与评测异常退出墙钟恢复均由 CPU 故障注入测试覆盖（包括
  拒绝时 `cuda_initialized=false`，发生在任何启动器执行之前）；真实 GPU 进程强杀/Isaac Lab 初始化
  中断行为与 GPU E1/E2/E3 执行仍为 `NOT_RUN`。
