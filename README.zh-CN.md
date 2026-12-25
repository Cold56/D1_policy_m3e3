# D1 Policy M3E-3 — DynaMimic-D1 COMFix+WM-V1

独立 **纯 BASE** 部署仓库（v1.0.0 部署面），并附带可选独立训练/评测复现闭包（v1.1.0 候选，尚未发布），
对应冻结的 D1 轮足四足策略 **`DynaMimic-D1 COMFix+WM-V1`**（`M3E-3`，`random_scratch`，`seed=101`，
`u1800`）。

- **策略接口**：59D Actor 观测（54D 本体感知 + 5D 命令）→ 16D 动作，history length = 1。
- **控制频率**：物理 200 Hz（`sim_dt = 0.005 s`），decimation = 4，策略 **50 Hz**。
- **运行模式**：仅纯 BASE。部署/推理面（`src/`、`assets/`、运行时脚本）不包含附加稳态保持、外环、
  锁轮控制器、训练框架、可微世界模型、Critic、优化器或 ReplayBuffer；推理不依赖原科研仓库、本机
  绝对路径或训练期世界模型。可选完整训练与同口径评测闭包位于 `training/`（见
  [TRAINING.zh-CN.md](TRAINING.zh-CN.md)）。
- **运行依赖**：策略推理只需 PyTorch + NumPy；交互仿真需要 `mjlab` 或 `Isaac Lab / PhysX` 环境。

> **状态与安全边界**：本策略仅为**仿真科研候选**，未通过实机资格认证；`320 N` 接触力门禁**未全面通过**；
> 底盘资格保持 **HOLD**；**不授予任何实机部署许可**。运行前请阅读[已知局限](#已知局限)。

## 目录结构

```
├── assets/policy/actor_deploy_weights.pt              # 冻结 Actor 权重（SHA-256 cf28b56a…）
├── assets/policy/m3e3_dynamimic_comfix_wmv1_cfg.json  # 冻结配置（SHA-256 05e98a2c…）
├── assets/robot/mjlab/                                # d1_w0_robot.xml + 11 个 STL 网格
├── assets/robot/isaaclab/                             # 动力学 URDF、动力学 USD、全外观 USD 层
├── src/d1_policy_m3e3/
│   ├── interface.py     # 59D↔54D+5D 映射、关节映射、PD/动作限幅、执行器力矩律
│   ├── policy.py        # 纯 PyTorch 59D→16D 独立 Actor 与归一化推理封装
│   ├── config.py        # 资产路径、SHA-256 fail-closed 校验、冻结配置校验
│   ├── commands.py      # 纯 BASE 键盘命令状态机、遥测与预检辅助
│   ├── sensors.py       # 接触力读取辅助
│   ├── sim_mjlab.py     # 最小 mjlab 环境配置 + CPU XML 校验
│   ├── mjlab_player.py  # mjlab（MuJoCo Warp）交互入口 / CPU 预检
│   ├── physx_env.py     # 最小 Isaac Lab / PhysX 环境配置（仅在 App 启动后导入）
│   └── physx_player.py  # Isaac Lab / PhysX 交互入口 / CPU 预检
├── training/            # 可选独立训练 + E1/E2/E3 复现闭包（未发布候选）
├── tests/               # CPU 一致性/金标准测试 + 发布完整性/凭证/路径检查 + 训练 CPU 回归
├── environment/         # 锁定依赖配置与说明
├── scripts/             # run_mjlab.sh、run_physx.sh、verify_cpu.sh、install_cpu_env.sh
├── licenses/            # DynaMimic Apache-2.0 与 Isaac Lab BSD-3-Clause 许可文本
├── SHA256SUMS.json      # 全量文件 SHA-256 清单
├── PROVENANCE.md        # 训练/评测溯源与资产指纹
├── THIRD_PARTY_NOTICES.md
└── LICENSE              # Apache-2.0
```

## 快速开始（仅 CPU）

```bash
# 1) CPU 一致性、哈希校验、命令语义与发布卫生检查
PYTHON_BIN=python3 bash scripts/verify_cpu.sh

# 2) 可选：创建隔离 CPU 环境（需要网络安装 torch/numpy）
bash scripts/install_cpu_env.sh
PYTHON_BIN=.venv-cpu/bin/python bash scripts/verify_cpu.sh

# 3) mjlab 启动前预检（仅 CPU；不启动 GPU、窗口或物理步）
CUDA_VISIBLE_DEVICES="" PYTHON_BIN=/path/to/mjlab-env/bin/python \
  bash scripts/run_mjlab.sh --dry-run-preflight

# 4) Isaac Lab / PhysX 启动前预检（仅 CPU；不导入 Isaac Sim/Kit）
CUDA_VISIBLE_DEVICES="" PYTHON_BIN=/path/to/isaaclab-env/bin/python \
  bash scripts/run_physx.sh --dry-run-preflight
```

两项预检均输出 `"status": "CPU_PREFLIGHT_PASS"` 的 JSON，并校验全部 25 个冻结资产、
59D↔54D+5D 往返一致性、Actor 与直接 SM 空间推理一致性及命令控制器冒烟行为。

## 交互运行

默认且唯一模式为**纯 BASE**，不提供任何附加模式切换键。

```bash
# mjlab（Python 3.13 + mjlab 1.6.0 + MuJoCo Warp 4.0.1 + GLFW）
PYTHON_BIN=/path/to/mjlab-env/bin/python bash scripts/run_mjlab.sh

# Isaac Lab / PhysX（Python 3.11 + Isaac Lab 0.54.2 + Isaac Sim 5.1.0）
PYTHON_BIN=/path/to/isaaclab-env/bin/python bash scripts/run_physx.sh [--usd-mode visual|dynamics]
```

两套入口均执行 200 Hz 物理（每 50 Hz 策略步 4 个物理子步），应用完全一致的冻结 59D→16D 推理链，
并在接触力超过 `320 N` 时显示/打印提示（仅为提示，不构成门禁或安全保护）。可用 `--out-dir DIR`
保存会话摘要 JSON。

### 键盘控制

| 按键 | 功能 |
| --- | --- |
| `W` / `S` | `vx` 前进 / 后退（斜率限幅） |
| `A` / `D` | `vy` 左移 / 右移 |
| `Q` / `E` | `wz` 左转 / 右转 |
| `T` / `G` | 升高 / 降低目标高度（保持） |
| `R` / `F` | 在当前高度单次门控范围内增大 / 减小俯仰 |
| `Space` | 立即将 `vx, vy, wz` 清零（保持高度/俯仰） |
| `H` | 回到默认姿态：高度 0.35 m、俯仰 0 |
| `C` | 切换跟踪 / 固定俯视相机 |
| `P` | 暂停 / 恢复物理推进 |
| `Backspace` | 重置机器人并清空按键 |
| `Esc` | 退出 |

窗口失去焦点时立即清空按键，速度平滑衰减到零，姿态保持。

## 冻结接口契约

| 项目 | 数值 |
| --- | --- |
| Actor schema | `d1-sm-native-5d-actor-deploy-v1` |
| Actor 本体感知 | 54 = `g_b(3), w_b(3), qj_rel_isaac(16; 轮关节位置置零), vj_isaac(16), last_action_sm(16)` |
| 五维命令 | 5 = `[vx (m/s), vy (m/s), wz (rad/s), target_height (m), target_pitch (rad)]` |
| Actor 输入 | 59D = 54D 本体感知 + 5D 命令，history = 1 |
| Actor 网络 | 速度编码器 MLP `5→2048→1024→512→256→32`（tanh 隐变量），解码器 `86→2048→1024→512→256→16`，输入/目标归一化 `min_std_floor=0.05`，冻结零维 `[9,13,17,21]` |
| 动作 | 16D Isaac 腿主序 `[FL hip,thigh,calf,wheel, FR …, RL …, RR …]`；网络在 SM 腿优先-轮在后空间限幅后映射回 Isaac 顺序 |
| 物理 / 控制 | `sim_dt=0.005 s`（200 Hz），decimation `4`，策略步 `0.02 s`（50 Hz） |
| 默认姿态 | `[0.0, 0.8, -1.5, 0.0] × 4`（Isaac 顺序）；URDF 初始高度 0.4524 m，MJCF 初始高度 0.48 m |
| 腿部 PD | hip `Kp=100, Kd=4.0`；thigh/calf `Kp=80, Kd=2.5`；力矩限幅 ±80 N·m；速度限幅 20 rad/s |
| 轮端力矩律 | `tau_w = clip(2.5*a_w - 0.5*dq_w, -12, 12)` N·m；速度限幅 30 rad/s |
| 动作缩放 / 偏置 | 腿 `hip 0.125, thigh 0.25, calf 0.25`，偏置 `0, 0.8, -1.5`；轮 `5.0`，偏置 `0` |
| 关节限位 | hip `[-0.7854, 0.7854]`，thigh `[-1.8326, 3.4034]`，calf `[-2.72, -0.85]`；轮原始动作 `[-6, 6]` |
| 命令范围 | `vx [-0.40, 0.40]`，`vy [-0.30, 0.30]`，`wz [-0.45, 0.45]`，`h [0.28, 0.45]`，`pitch [-0.21, 0.21]` |
| 默认命令 | `[0, 0, 0, 0.35 m, 0]`；高度斜率 `0.04 m/s`；俯仰斜率 `0.16 rad/s` |
| 俯仰单次门控 | `p_exec = p_cmd · clip((h - 0.30)/0.10, 0, 1)` 仅应用一次 |
| 观测缩放 | Isaac Lab 59D 中 `w_b × 0.25`、`cmd_vel × (2,2,0.25)`、`vj × 0.05`；部署 Actor 内部逆缩放 |

## 资产与校验和

全部 25 个内置资产在 `src/d1_policy_m3e3/frozen_assets.py` 中固定 SHA-256，`SHA256SUMS.json`
覆盖仓库全部发布文件。核心资产：

| 资产 | SHA-256 |
| --- | --- |
| `assets/policy/actor_deploy_weights.pt` | `cf28b56adeb8a78330e4967d961ed61735c8f5d70209eab9778ecd95c8bac12a` |
| `assets/policy/m3e3_dynamimic_comfix_wmv1_cfg.json` | `05e98a2c3801ba9aedc5f17ff58ce3dce1ddeffb641cef7cf5c5fc34703dce9d` |
| `assets/robot/mjlab/d1_w0_robot.xml` | `5379e1276193f48f17adda251b2a49619ccb3d51c0b45d618c469f13aa2dc77a` |
| `assets/robot/isaaclab/d1_installed_dynamics_only.urdf` | `225b636cc67cb640774896363c464443990eb6714c55a7e3b72334d3bc75958c` |
| `assets/robot/isaaclab/dynamics/d1_installed_dynamics_only_usd/d1_installed_dynamics_only.usd` | `13c60968a13ccb3965a33e6bcc1bae51d2d8ac0f7e2624239abc34ffdbeb9bd7` |

仓库仅包含 22.9 MB 部署 Actor，**不包含**完整训练检查点、世界模型权重、Critic、优化器、
ReplayBuffer 或历史策略。

## 训练与评测复现（可选，v1.1.0 候选）

`training/` 目录包含 `DynaMimic-D1 COMFix+WM-V1` 的独立训练与同口径评测复现闭包：官方 DynaMimic
固定 commit 物理子集及许可证、D1 16-DoF 动力学/COMFix/WM-V1、完整奖励/课程（含 `iter 500→1100`
侧向刮擦线性爬坡）、Actor/Critic/WM 联合训练、CUDA Graph 工程修复、checkpoint/恢复、依赖锁定与
E1/E2/E3 评测入口。详见 [TRAINING.zh-CN.md](TRAINING.zh-CN.md)（中文）/
[TRAINING.md](TRAINING.md)（English）以及 `training/reference_metrics.json`。

> **状态：** v1.1.0 为**尚未正式发布的构建候选**。`main` 已公开源码候选，但无 `v1.1.0` tag/Release。
> CPU 预检、CPU mock 回归与评测预检已通过；全新完整 GPU 重训与全新 GPU 评测为 **NOT_RUN**，需另行
> 授权。CPU 预检/mock 通过不等于 GPU 复现成功。
>
> **可靠性保护（Supervisor P1/P2）：** 训练与 E1/E2/E3 在 CUDA/Isaac Lab 初始化或物理步进前
> fail-closed 核验冻结规范合同路径/SHA-256（`frozen_contract.py`），并共用基于持久化 UTC 时间的
> 评测异常退出墙钟结算（`repro_ledger.py`）；详见 `TRAINING.zh-CN.md` §4.4。

## 来源与贡献说明

本仓库发布 D1 科研主线 `M3E-3` 冻结 Actor：

- **原始方法与上游代码**：*DynaMimic: A Physics-Informed World Model for Humanoid Motion Tracking*
  （Xing 等，arXiv:2611.32944v2），官方仓库 <https://github.com/AgibotTech/Dynamimic>
  commit `635a38501fbf0ee56e60ded9a1ee4f780cbbfa11`（2026-12-15），**Apache-2.0**；
  上游许可文本保存在 `licenses/Dynamimic-LICENSE-Apache-2.0.txt`。部署面未打包上游源码或预训练权重；
  可选 `training/` 闭包仅逐字引入上述 7 个底层物理文件（哈希与许可见 `training/PROVENANCE.md`）。
- **COMFix + WM-V1 适配贡献**：D1 16-DoF 轮足四足任务/物理/执行器接口适配；`COMFix` 修复名义质心
  重复计入缺陷；`WM-V1` 增加载体坐标系线速度/角速度直接监督（`wmv1_add_vb_wb_loss: false → true`，
  1/44 权重、零稀释基础损失）。候选从随机初始化 `random_scratch`、`seed=101`、1800 次更新训练，
  相对冻结 COMFix 基线仅改变唯一科学变量。
- **评测边界**：双引擎 mjlab/PhysX 评测、62 s 驻停、320 N 冲击事件率、L2/L3 世界模型诊断与独立审查
  摘要见 `PROVENANCE.md`；单种子与科研候选状态明确保留。

## 已知局限

- **仅为仿真科研候选**：未实机认证、非安全认证控制器、不保证机载硬实时；**不授予实机部署许可**。
- **`320 N` 门禁未全面通过**：mjlab **全部 5 个 62 s 驻停**峰值 `Fz = 360–381 N`（>320 N；COMFix
  218–230 N）；PhysX 驻停峰值为 287–313 N。动态 `>320 N` 事件率较 COMFix 下降 19.8%（mjlab）/
  13.7%（PhysX），但峰值 `Fz` **上升 39.6% / 7.9%**（达 850.9 N / 892.9 N）；PhysX 接触力门禁
  18/26、综合通过 16/26。存活、定位精度与接触安全资格必须分开表述；界面/终端的 `>320 N` 提示不构成保护。
- **底盘资格保持 HOLD**；`112` 例封存测试集保持封存且未运行。
- **单条训练谱系 / 单种子（`seed=101`）**：包含一次热保护强停后的恢复（CPU 100 °C 为紧急护停事件，
  不是推荐工作温度）；不宣称统计普适性或多种子置信区间。
- **性能权衡**：`pitch ±10°` 驻停漂移相比 COMFix 在双引擎均增大；L3 退化仅限特定尺度/轨道/时域/
  指标（见 `TRAINING.zh-CN.md` §7.3）；按 `ERR-M3E3-CPU-01..04` 修正后的同状态配对 CPU 评测仅支持
  部分状态分布依赖性（旧切片暂停引用）。
- **适用范围**：仅 `DR=0`、名义质心与名义摩擦条件；`EE_0.5m` 是虚拟参考点指标，不是机械臂末端
  实测；不宣称复杂地形、携臂或实机泛化。
- **仅纯 BASE**：不包含附加稳态保持、外环漂移补偿、锁轮或跌倒恢复控制器；操作者须自行监督、
  设置急停与安全限幅。
- **验证范围**：CPU 推理/接口一致性、CPU 训练 mock/预检、CPU 评测预检与校验和/发布卫生检查已执行；
  完整 GPU 重训/评测与独立 E3 包装器 GPU 等价性仍为 **NOT_RUN**，需另行授权/执行。`main` 已公开
  源码候选，但 **v1.1.0 尚未正式发布**（无 v1.1.0 tag/Release）。

## 许可

自有部署代码、文档、策略权重与项目授权的 D1 机器人部署资产采用 Apache-2.0；第三方组件按其各自
许可执行。详见 `LICENSE`、`NOTICE`、`THIRD_PARTY_NOTICES.md` 与 `licenses/`。

English README: [README.md](README.md).
