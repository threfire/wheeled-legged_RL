# Holepass-leg v2 配置独立化

目的：为 v2 保留自己可修改的奖励、环境和训练配置，不再需要为了调整 v2
去修改 V14 或旧 Dogleg。此次仅整理代码归属，保留当前训练的有效参数与公式。

## 文件与复制来源

| v2 文件 | 复制来源 / 职责 |
|---|---|
| `rewards_cfg_v2.py` | 当前实际生效的 37 项奖励权重、69 项奖励形状参数和开关 |
| `rewards_v2.py` | `wheelbipe25_v3/env.py` 的 `_get_rewards`，公式与执行顺序保持原样 |
| `base_env_cfg_v2.py` | `wheelbipe25_v3/env_cfg.py` 的实际配置基类和事件 |
| `locomotion_env_cfg_v2.py` | `wheelbipe_V14/env_cfg.py` 的 Flat 配置和事件 |
| `mechanism_env_cfg_v2.py` | `wheelbipe_V14/dogleg_env_cfg.py` 的 Dogleg Flat 配置和事件 |
| `cfg_utils_v2.py` | `wheelbipe_V14/cfg_utils.py` 的配置辅助函数与常量，使用 v2 命名 |
| `base_env_v2.py` | `wheelbipe25_v3/env.py` 的环境运行代码，奖励计算移至 `rewards_v2.py` |
| `terrain_env_v2.py` | `wheelbipe_V13/env.py` 中原先处于实际继承链上的环境逻辑 |
| `control_env_v2.py` | `wheelbipe_V14/env.py` 的环境逻辑 |
| `mechanism_env_v2.py` | `wheelbipe_V14/dogleg_env.py` 的机构与奖励后处理逻辑 |
| `ppo_cfg_v2.py` | 原先实际生效的 V14/Dogleg PPO 配置，直接继承 Isaac Lab Runner 配置 |
| `env.py`、`env_cfg.py` | 保留原有 v2 新 CAD 的 IK、被动气弹簧、重置和频率配置入口 |
| `agent_world/assets/holepassleg_v2.py` | 直接定义资产和执行器，保留原先继承得到的数值 |

类名改为 `HolepassV2*`，配置常量改为 `HOLEPASS_V2_*`，局部辅助函数使用 v2 命名。
复制文件保留原始 MIT 版权信息和来源说明。
旧 Dogleg 的 IK 查表后备实现不再引入；v2 始终使用 `env.py` 中新 CAD 的 IK 表。

任务 ID 继续为 `Robotics-Dogleg-Holepass-v2`，checkpoint 后缀继续为 `hpv2`。
`env_cfg.py` 仍导出 `HolepassV2PPORunnerCfg`，以兼容既有验证和测速脚本；
注册的 PPO 入口指向 `ppo_cfg_v2.py`。

## 共用基础设施

v2 的任务实现不再导入 V14、V13、25_v3 或旧 Dogleg 的环境/配置/资产实现。
公共的 Isaac Lab、RSL-RL、MDP 事件函数、地形管理器、状态机库和通用工具继续共用。
本次没有分叉整个仿真或 PPO 框架。

## 验证

- 独立化前后实例化配置并比较完整 `env.to_dict()` 与 `runner.to_dict()`：完全一致。
- 所有 37 项奖励权重和 69 项形状参数均核对独立化前的有效值，含 V14 的覆盖项。
- 环境运行方法按 AST 核对原实现，允许 v2 命名替换；奖励计算方法保持原样。
- CPU 上 2 个环境完成 1 轮 PPO，验证任务注册、资产加载、重置、35 维策略观测、
  78 维 critic 观测、6 维动作、奖励计算和优化更新。
- 验证日志放在 `/tmp/hpv2_isolation_smoke/`，没有混入生产 TensorBoard 日志目录。
- 没有停止、重启或修改正在运行的生产训练进程。

以上验证用于确认代码独立化未改变当前配置和正常执行路径，
不用于评估训练后的策略能力。

## 后续修复：导轮接触列表

完成上述独立化基线校验后，额外修复了继承配置的导轮命名漏配。
新增 `chassis_roller_body_names`，将八个真实导轮刚体同时加入非期望接触和接触重置列表，
并增加名称及列表覆盖检查。它是明确的训练行为变更；因此从这一修复起，
新启动训练的接触判定不再与独立化前完全相同。原有奖励权重、力阈值和持续判定保持原值。
