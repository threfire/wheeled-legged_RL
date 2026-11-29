# V14 与 Fudan 轮足训练框架、奖励和课程梳理

整理日期：2026-11-29。本文依据当前工作区的 V14 源码，以及 Fudan 开源仓库
`yly-true/fudan_rl_wheel_leg` 在 commit `8204e853dfd2ed06d85a322e1a998c3d20a3be2c`
的 `plane/`、`jump/` 源码。当前工作区的 V14 文件包含后续本地实验调整，故凡涉及“V14 原始作者版本”的结论，需以作者仓库对应 commit 交叉核实；本文标明的是工作区可直接确认的实现。

## 先看框架差异

| 项目 | V14 | Fudan 开源仓库 |
|---|---|---|
| 仿真/训练代码 | Isaac Lab direct 环境，任务在 `wheelbipe_V14` 注册 | Isaac Gym 风格 `wheel_legged_gym`，PPO runner |
| 平地任务 | Flat-v0，统一采样速度、高度命令 | `plane/` 训练线，速度、高度命令和通用地形支持 |
| 空中训练 | Flat-v1 启用 airborne 状态机，并从空中随机重置学习空中和落地 | `jump/` 训练线检测自然离地，用接触状态门控腾空奖励 |
| 跳跃触发 | Flat-v0 的 `jump_takeoff_permission_cfg` 默认关闭；Flat-v1 重点是空中/落地预训练 | jump 配置没有显式跳跃命令维度；环境自动检测双轮/双足离地，奖励鼓励起跳与腾空 |
| 台阶 | Rough 资产/地形及扫描支持；不能据此认为所有 V14 版本都有独立“上台阶状态机” | 通过混合地形中的上台阶/下台阶地形和 terrain curriculum 学习，没有独立 stair one-hot |
| 课程 | 版本配置显式开关不同功能；Flat-v1 / Rough-v1 继承关系明确 | 地形难度根据行走距离和追踪奖励上/下调；速度命令课程另有开关 |

两边都可以用单策略适应多种情况，但课程接口不同。V14 用状态机/标志补充任务阶段；Fudan 的 `jump/` 代码主要根据接触自动辨认腾空，并在统一策略上叠加跳跃相关奖励。它们不是完全相同的跳跃实现。

## 本地 V14 的共用训练骨架

### 策略和 PPO

V14 默认 PPO actor/critic 为 `[256, 128, 64]`、ELU、初始动作噪声标准差 1.0。V14 flat runner 使用自适应学习率，初始学习率 `1e-4`、每轮每环境采集 24 个步、5 个 learning epochs、4 个 minibatches、`gamma=0.99`、`lam=0.95`、`desired_kl=0.01`。实际网络观测维度取决于所选观测流与模式标志；普通 V14 配置预留 7 维 `normal/stair/slope/recover/jump/height_target/state_time` 控制模式块。

### Flat-v0（`WheelbipeV14FlatEnvCfg`）的命令、姿态和奖励

Flat-v0 的基础命令包含前后速度、角速度和机体高度：`vx` 默认 `[-2.7, 2.7] m/s`，`vy=0`，`wz` 默认 `[-2π, 2π] rad/s`，高度目标为 `0.20–0.42 m`。约 10% 环境是零速站立命令。重置时使用腿长/腿角的随机 IK 姿态；V14 base 设定 `leg_length_range=[0.13,0.32] m`、`leg_angle_range=[-90°,135°]`，并没有气弹簧以外的“先前进再倒退”的分段训练阶段。

| 奖励项（配置权重） | 目标 |
|---|---|
| `track_lin_vel_xy=1`，`track_ang_vel_z=1` | 跟踪线速度和偏航角速度 |
| `track_lin_vel_xy_square=-1`，`track_ang_vel_z_square=-1` | 限制追踪误差 |
| `track_height_exp_tight=1`，`track_height_square=-1` | 追踪机体高度 |
| `flat_orientation_x/y_exp=1`，`flat_orientation_x/y_v=-2` | 保持机体姿态、抑制姿态角速度 |
| `stand_still_lin_vel=-1` | 零命令时抑制漂移 |
| `termination=-200`，`undesired_contact=-2` | 摔倒终止和不期望碰撞惩罚 |
| 腿关节速度/加速度、动作变化、轮速/轮加速度、力矩、功率 | 惩罚高频、过大或耗能动作 |

`curriculum = None` 是 Flat-v0 当前配置，不会自动按训练奖励分阶段改变上述奖励权重。特殊速度桶有自己的训练轮次门控：基类配置中的 dash 从 2000 轮启用，spin-low 从 3000 轮、spin-mid 从 4000 轮启用；具体占比按 special-mode 桶定义，且以实际运行的配置为准。

### Flat-v1（`WheelbipeV14FlatEnvCfg_v1`）：空中姿态与落地预训练

V14 配置注释称 Flat-v1 为“腾空落地预训练”。它继承 Flat-v0 的速度任务，但增加：

- `predefined_reset_air`：约 30% 回合从空中姿态开始，根部高度 `0.12–0.42 m`，随机前向速度，腿长 `0.15–0.35 m`。
- 开启 airborne 状态机。检测到机体高度超过 `0.30 m`、轮子离地超过 `0.08 m` 并持续约 `0.02 s` 后，切到空中状态；以轮接触/机体接触和稳定时长判定退出。
- 空中保留速度、姿态等相关奖励，并配置落地前轮方向、落地速度和接触力等候选项。
- 生效的空中配置包含 `airborne_joint_pos_limits=-10`、`airborne_wheel_heading_x_centering=10`；共用 helper 为 Rough-v1 配置空中轮零力矩 `+20`、落地前轮定向速度 `+10`、方向速度不足惩罚 `-10`。
- `airborne_leg_length_min`、`airborne_wheel_height_below_base` 等 reward addition 在源码中有定义，但其权重行被注释，不能当成当前启用的奖励。
- 加入约 10% 非站立零速度命令桶；dash 设为 20% 非站立桶。地面预设姿态正/负方向概率调整为 20%/10%。

因此，Flat-v1 的核心是让机器人从空中状态学习姿态和落地；它不是“每个课程回合都从地面执行一次完整起跳”。基础 `jump_takeoff_permission_cfg.enabled=False`，也没有在该版本里配置“每回合自动起跳”的概率课程。

### Flat-v2（`WheelbipeV14FlatEnvCfg_v2`）：云台旋转/平移命令

Flat-v2 以 Flat-v0 为基础，重点加入云台航向 PD 和 `gimbal_spin_translate` 命令桶；桶占非站立环境的 20%，命令含高速自旋与云台坐标系的平移速度/方向。启用该模式时抑制普通线速度追踪奖励，改用云台坐标系速度、速度大小、方向奖励及误差惩罚。它不是 Flat-v1 的空中落地训练后继，配置继承关系是 Flat-v0。

### Rough-v0（`WheelbipeV14RoughEnvCfg`）：小陀螺/旋转地形

Rough-v0 继承 Flat-v2，使用旋转/粗糙地形集。当前代码显式关闭 airborne 状态机和 wheel-forward scan；`predefined_reset_air` 也保持关闭。它降低 `wheel_power`、`joint_torque` 惩罚到 `-1e-5`，站立速度惩罚为 `-1`。虽然特殊 spin 桶开始轮次被设为 0，但其 `rel_envs` 并非在该类中重新打开，最终占比需看父类实例化后的配置。

### Rough-v1（`WheelbipeV14RoughEnvCfg_v1`）：空中/落地训练迁移到粗糙地形

Rough-v1 直接继承 Flat-v1，然后启用粗糙地形运行配置：terrain generator 的难度课程开启，空中状态机和前向地形扫描开启，空中时可按地形配置重采样速度命令；`track_lin_vel_xy` 提到 `1.25`，力矩和轮功率惩罚调整为 `-1e-5`。它保留 Flat-v1 的空中初始姿态与空中/落地奖励。

V14 的 scanner 是地形观测/高度调整支持；在当前 V14 环境配置中没有一个统一启用的 `stair_state_machine_cfg` 作为所有版本共用的显式“上台阶模式”。不要把“rough 地形里包含台阶”“前向扫描”与“独立台阶状态机”混为一件事。

### 其他 V14 算法配置

`Flat-DreamWaQ`、`Flat-HIM`、`Flat-NP3O-Barlow` 是不同 actor/状态估计或约束算法实验，不是新的地形任务课程：DreamWaQ/HIM 使用历史观测与估计器结构；NP3O-Barlow 增加 cost 通道和约束项。其 reward/课程可能继承或被各自配置重写，查看实验时应以该任务最终 dump 的 `env.yaml`、`agent.yaml` 为准。

## Fudan 开源框架

引用仓库：[`yly-true/fudan_rl_wheel_leg`](https://github.com/yly-true/fudan_rl_wheel_leg)，本文查看版本：[`8204e853`](https://github.com/yly-true/fudan_rl_wheel_leg/tree/8204e853dfd2ed06d85a322e1a998c3d20a3be2c)。它基于 Isaac Gym 风格的 `wheel_legged_gym`/PPO 实现，仓库有 `plane/` 和 `jump/` 两条相关代码线。以下配置值针对该 commit 的 `jump/` 文件，不能直接推断所有历史实验日志使用完全相同的数值。

### Plane 平地基线

`plane/` 配置使用 25 维单帧本体观测、5 帧历史、6 维动作，PPO rollout 为每环境 48 步。该分支的基础 reward scales 包含：线/角速度追踪各 `+1`，高度跟踪 `+1`，姿态惩罚 `-100`，竖直速度 `-1`，横滚/俯仰角速度 `-0.2`，标称关节状态 `-1`，关节速度 `-5e-5`、加速度 `-2.5e-7`、力矩 `-1e-4`、动作变化 `-0.01`、动作平滑 `-0.01`、碰撞 `-1` 和关节限位 `-1`。Fudan 会把各项 reward 乘 `dt`，并把单项每步奖励裁剪在 `±clip_single_reward * dt`。

Plane 文件的默认 `mesh_type` 是 plane；同一套 terrain 配置还定义混合地形的比例与 terrain curriculum，因此“plane 分支文件”不等于每一条 plane 日志都在粗糙地形训练。具体以该次 run 保存的配置和日志目录为准。

### 地形和课程

`jump` 配置的地形比例是 `[0.2, 0.2, 0.2, 0.1, 0.2, 0.1]`，源码注释顺序为平地、平滑坡、粗糙坡、上台阶、下台阶、离散地形。terrain curriculum 开启，terrain level 按 episode 里走过的距离升/降：走得足够远升难度，走得少且线速度追踪差则降难度。`commands.curriculum=False`，所以这一配置没有开启独立的线速度命令范围课程。

其普通命令为 `vx∈[-2.1,2.1] m/s`、`wz∈[-2,2] rad/s`、高度命令 `0.12–0.15 m`，命令约每 20 秒重采样；没有“上台阶 one-hot”或“跳跃 one-hot”命令。台阶通过混合地形训练，难度由 terrain curriculum 管理，而不是专门 state machine。

### Jump 训练如何工作

`jump/wheel_legged_gym/envs/base/legged_robot.py` 的 `check_jump()` 在每个物理更新后查看两只轮/足是否都脱离接触，自动设置 `was_in_flight`。这不是靠人按键，也不是从配置中的 discrete jump command 触发。PPO 在统一策略中通过状态和奖励学习何时/如何自然离地。

jump 配置的主要奖励如下：

| 奖励项 | 权重 | 代码定义概要 |
|---|---:|---|
| `flight` | `0.15` | airborne 布尔奖励 |
| `encourage_jump` | `1.0` | 鼓励离地；包含首次接触时累计项及正向根部竖直速度项 |
| `line_z` | `6.0` | 腾空状态下的正向竖直速度 |
| `base_height_flight` | `6.0` | 腾空时根部高度靠近 `0.65 m` |
| `takeoff_extend` | `0.5` | 轮仍接触且竖直速度大于 `0.15 m/s` 时，鼓励虚拟腿长靠近 `0.31 m` |
| `leg_tuck` | `1.7` | 腾空中鼓励虚拟腿长靠近 `0.16 m` |
| `pen_theta_no0` | `-2.0` | 惩罚腿摆角偏离 0 |
| `orientation` | `-25.0`，`ang_vel_xy=-0.1` | 保持机体直立并限制横滚/俯仰角速度 |
| `action_rate=-0.04`、`torques=-0.00005`、`nominal_state=-1`、`collision=-1` | 平滑、能耗/力矩、关节标称姿态和碰撞约束 |

根高度 `0.65 m` 是该 jump reward 的绝对根高度目标，不代表从地面起跳高度为 65 cm。空中检测只用接触信号；奖励中并没有“起跳前先蹲到某目标，再快速伸腿”的硬编码动作序列。`check_jump()` 不足以单独证明已经学会有用的主动跳跃：还要同时看峰值高度、腾空持续时间和落地后稳定性。

### Fudan 与 V14 的关键差别

1. **跳跃开关**：Fudan jump 线用自动离地检测和连续奖励塑形；V14 Flat-v1 主要用空中随机重置学习空中/落地，二者课程起点不同。
2. **台阶组织**：Fudan 用混合 terrain proportions 和 terrain-level curriculum；V14 Rough 是自己的 rough terrain generator、扫描器和可选 state-machine 组件。
3. **阶段表达**：Fudan jump 线核心状态是 airborne/contact，加上虚拟腿长 `L0`、腿角 `theta0`；V14 额外预留 7 维控制模式块，可给 stair/slope/recover/jump/height target 等状态提供显式信号。
4. **奖励意图相似、实现不同**：两边都能看到向上速度、腾空高度、伸腿/收腿、直立和碰撞相关目标，但阶段门控、观测、目标数值、任务采样不能按权重数值一一等同。

## 复现实验时的核对清单

- 先核对实际 Gym task ID 和最终生成的 `params/env.yaml`；类名或文件名不能单独证明课程已经启用。
- 检查 `airborne_state_machine_cfg.enabled`、`jump_takeoff_permission_cfg.enabled`、`predefined_reset_air.enabled`、`commands.special_modes` 的有效值。
- 检查每个 reward key 是否在 `cfg.rewards` 中有非零权重；`reward_additions` 仅有定义、没有权重时不会参与总奖励。
- 粗糙地形里检查 terrain proportions、curriculum 和扫描器是否真的进入最终 env dump。
- Fudan `jump/` 和 `plane/` 是不同代码线；日志目录/配置名应与实际训练入口对应，不能只看仓库名推断其配置。

## 源码索引

本地 V14：

- [`wheelbipe_V14/env_cfg.py`](source/agent_tasks/agent_tasks/direct/wheelbipe/wheelbipe_V14/env_cfg.py)：Flat-v0/v1/v2、Rough-v0/v1、reward 与课程定义。
- [`wheelbipe_V14/cfg_utils.py`](source/agent_tasks/agent_tasks/direct/wheelbipe/wheelbipe_V14/cfg_utils.py)：Rough runtime 组合、terrain helper、扫描配置。
- [`state_machines/airborne.py`](source/agent_tasks/agent_tasks/direct/wheelbipe/state_machines/airborne.py)：自动 airborne/landing 状态与相关奖励。
- [`agents/rsl_rl_ppo_cfg.py`](source/agent_tasks/agent_tasks/direct/wheelbipe/agents/rsl_rl_ppo_cfg.py)：V14 actor/critic 与 PPO 参数。

Fudan（固定 commit）：

- [`jump config`](https://github.com/yly-true/fudan_rl_wheel_leg/blob/8204e853dfd2ed06d85a322e1a998c3d20a3be2c/jump/wheel_legged_gym/envs/base/legged_robot_config.py)
- [`jump env/rewards`](https://github.com/yly-true/fudan_rl_wheel_leg/blob/8204e853dfd2ed06d85a322e1a998c3d20a3be2c/jump/wheel_legged_gym/envs/base/legged_robot.py)
- [`plane config`](https://github.com/yly-true/fudan_rl_wheel_leg/blob/8204e853dfd2ed06d85a322e1a998c3d20a3be2c/plane/wheel_legged_gym/envs/base/legged_robot_config.py)
- [`plane env/rewards`](https://github.com/yly-true/fudan_rl_wheel_leg/blob/8204e853dfd2ed06d85a322e1a998c3d20a3be2c/plane/wheel_legged_gym/envs/base/legged_robot.py)
