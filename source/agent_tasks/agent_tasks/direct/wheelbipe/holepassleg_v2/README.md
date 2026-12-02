# Holepassleg-v2：新 Dogleg 实体气弹簧训练资产

任务：`Robotics-Dogleg-Holepass-v2`。来源是仓库内
`MuJoCo_Export_20261129_ThighMount/dogleg_floating.xml`，不替换原来的 Dogleg / Holepass 资产。

本目录由新气弹簧任务统一更名为 `holepassleg_v2`，当前仍采用已验证的平地训练配置。
训练配置位于本目录 `env_cfg.py`；资产配置为 `agent_world/assets/holepassleg_v2.py`，
USD、IK 表及验证报告位于 `agent_world/assets/usd_files/holepassleg_v2/`。
日志目录为 `logs/rsl_rl/holepassleg_v2/`，新 checkpoint 命名为 `model_<轮次>_hpv2.pt`。

TensorBoard 每次运行名用 `hpv2-物理频率-并行数-关键变体`，训练脚本自动加日期时间，
例如 `2026-11-30_10-20-30_hpv2-250hz-16384-rollerfix`。
可用 `RUN_NAME=...` 临时覆盖末尾标签；建议用简短字段记录频率、并行数和关键接触/奖励变更。
当前仍在运行的这次策略以旧导轮接触列表训练，目录已改为
`2026-11-30_06-25_hpv2-250hz-16k-pre-rollerfix`，名称明确标出它尚未包含导轮修复。
旧目录名保留为训练写入兼容目录，其中 `params/`、`git/` 和 `model_<轮次>_hpv2.pt`
通过符号链接指向新目录；事件文件只放在新目录，因此 TensorBoard 不会重复显示同一运行。
这样当前进程仍可用启动时记录的旧路径保存后续 checkpoint。

## v2 独立配置与奖励文件

v2 已复制原先实际依赖的 V14 / Dogleg 及底层环境代码，并改用本目录的
`HolepassV2*` 类。v2 的环境、配置、奖励及 PPO 不再继承旧任务的实现；
资产配置也直接定义 v2 的执行器和物理参数，不再复制 `Dogleg_CFG`。
本次整理保持当前有效配置及奖励公式不变。

| 要修改的内容 | v2 文件 |
|---|---|
| 奖励/惩罚权重、sigma、容差、奖励门控与接触力阈值 | [rewards_cfg_v2.py](rewards_cfg_v2.py) |
| 奖励计算公式及加权求和 | [rewards_v2.py](rewards_v2.py) |
| 生产频率、目标高度、腿长重置、实体气弹簧参数 | [env_cfg.py](env_cfg.py) |
| 速度命令、课程、观测、域随机化等平地配置 | [locomotion_env_cfg_v2.py](locomotion_env_cfg_v2.py) |
| PPO 学习率、网络、采集步数、优化参数 | [ppo_cfg_v2.py](ppo_cfg_v2.py) |
| 观测、动作、重置等底层运行逻辑 | [base_env_v2.py](base_env_v2.py)、[control_env_v2.py](control_env_v2.py) |
| 新模型 IK、气弹簧实际施力 | [env.py](env.py) |
| USD 路径、执行器、关节初始状态、求解器 | `source/agent_world/agent_world/assets/holepassleg_v2.py` |

奖励文件中的 `HOLEPASS_V2_REWARD_WEIGHTS` 是权重表，
`HOLEPASS_V2_REWARD_PARAMS` 是当前有效的形状参数和开关；配置初始化最后应用这两张表，
因此调整奖励时应优先修改这里。复制的基础配置保留原始默认项用于追溯，
最终生效值以 `rewards_cfg_v2.py` 为准。

Isaac Lab、通用 MDP 随机化函数、地形管理器和共享状态机库继续作为公共基础设施使用。
独立复制的来源、依赖和验证结果见 [CONFIG_ISOLATION_V2.md](CONFIG_ISOLATION_V2.md)。
启动命令和任务 ID 不变。当前已启动的 Python 训练进程继续使用它启动时加载的代码；
这些文件在下次启动训练时加载。

## 渐进式高度响应与原地跳跃预训练

新增任务 `Robotics-Dogleg-Holepass-Progressive-Pretraining-v2` 使用独立环境入口，
不会改变平地基线及已经运行的训练。阶段从新训练的 iteration 0 计数：

| 新迭代 | 课程 | 样本分配 |
|---:|---|---|
| 200 | 简单高速高度阶跃，目标高度 26～34 cm | 普通命令组中 20%，速度命令改采样为 `vx∈[-1,1] m/s`、`wz∈[-1,1] rad/s` |
| 700 | 进阶高度阶跃，目标高度 18～42 cm | 普通命令组中另外 20%，简单档保留 |
| 1200 | V14 风格空中初态与落地恢复 | 重置样本 30% |
| 1700 | 高姿态稳定后切至 18 cm 低姿态并完成落地 | 高姿态收腿课程 |
| 2200 | 原地跳跃课程 | 重置样本 20%，整个回合 `vx=0`、`wz=0` |

阶跃环境在普通速度命令组中独立分配，不再等待回合 2 秒或按原有速度命令碰运气筛选。
阶跃环境的线速度与角速度命令都在 `[-1,1]` 内独立随机采样。
从第 0 轮起，dash、spin_low、spin_mid 分别占合格非站立命令环境的 5%。
跳跃样本先以 18 cm 为机身高度目标，等待双轮接地、机身直立、竖直速度和倾转速满足稳定条件
并持续 0.2 秒；随后才置位 7 维观测中的 `jump` 标志，并立即进入蹬地阶段，不再插入额外等待。
蹬地目标按课程为 45/55/65 cm；向上速度奖励采用 Fudan 风格，腾空阶段权重为 6。
腾空向上速度达到至少 0.5 m/s、随后下降 0.05 m/s 时切到 18 cm 收腿目标，落地目标为 30 cm。
课程保留 17 cm 软高度惩罚、16.5 cm 硬保护，以及正立和双轮稳定落地判定。
跳跃回合优先于空中重置及高姿态收腿分配。
观测维数和动作维数不变。

待当前训练结束后，设置 `CHECKPOINT_PATH` 为最终 `.pt`，运行
`scripts/start_holepassleg_v2_progressive_pretraining.sh`。启动脚本只加载匹配的策略权重，
创建新优化器，并从 iteration 0 启动课程。并行数、迭代数和运行名可通过 `NUM_ENVS`、
`MAX_ITERATIONS`、`RUN_NAME` 环境变量调整。

## 生产仿真与控制频率

- 物理频率 **250 Hz**，`sim.dt=0.004 s`。
- 策略/环境控制频率 **50 Hz**，`decimation=5`，每 **20 ms** 生成一组 35 维观测和更新一次 6 维动作。
- 接触传感器更新间隔 **0.004 s**，渲染间隔为 5 个物理步。
- 求解器仍为 **12 次位置 / 6 次速度迭代**。只修改 v2，V14 和 v1 配置不变。
- 沿用频率对照测试的延迟“步数”设置：观测 `[1,4]`、动作 `[1,3]`，每步现为 4 ms。当前 `torch.randint` 的上界不包含在内，因此实际随机观测延迟为 **4/8/12 ms**，动作延迟为 **4/8 ms**；默认观测初始化延迟为 4 ms。没有额外换算回原先 5 ms 物理步的延迟时长。
- PPO 每轮每环境采集 **24 个控制步**，对应 **0.48 s** 物理时间；`training_progress_steps_per_iteration=24`，环境内课程计数与 runner 一致。
- `gamma=0.99`，`lam=0.95`，恢复 V14 原来 50 Hz 下的参数。其余 PPO 参数和奖励权重保持不变。
- 连续终止条件阈值为 **20 个控制步**，在 50 Hz 下对应 **0.40 s**；其他以秒配置的超时按新环境步长换算。此项只影响使用持续判定的终止条件，不屏蔽数值异常等独立的即时保护。20 s 回合在日志中的 episode length 上限将恢复到约 999。
- 当前按测速结果采用 **16384并行、250 Hz物理、50 Hz策略**，每轮120个物理步。短测约10.90秒/轮，采样显存峰值18.72 GiB，单环境5秒保持测试闭链峰值约0.748 mm；这些是短测结果，不保证长期耗时与峰值恒定。详见 `outputs/benchmarks/holepassleg_v2_250_500hz/RESULTS.md`。历史500 Hz结果见 [CLOSURE_500HZ_TEST.md](CLOSURE_500HZ_TEST.md)。

`gamma` 是未来奖励折扣系数：隔 n 个控制步的奖励按 `gamma**n` 计入收益，值越接近 1，越重视较远的后果。并非每隔某个固定时间就完全看不到奖励。
`lam` 是 GAE 优势估计的参数：调节估计当前动作好坏时向后累计多少步的价值预测误差。较高值通常包含更远的反馈、偏差较小，但估计波动可能更大；不是学习率。
`termination_duration_steps` 是异常条件需要连续成立多少个控制步才触发对应终止；异常消失后相应计数清除。20 步不是整个回合时长，也不是所有重置的统一等待时间。

## 模型、坐标与碰撞

- 32 个刚体，31 个标量树状关节（另有浮动根），14 个闭链连接。新增的 4 个闭链连接是左右气弹簧前安装眼的 minus / plus 两点连接。
- 已修正左右第二髋关节：`rear1_joint` 的父刚体改为机身，两个髋驱动都对机身施加反作用力矩。CAD 源 XML 不改写；生成的 USD 和运行时 IK 使用机身驱动坐标。
- 原 XML 的 CAD 刚体原点距离机构约 2 m，不能直接用于机体高度或轮心位置观测。转换保留物理几何、关节锚点、质量、质心和惯量，将机体原点移到两侧髋轴中点，其余刚体原点移到真实关节锚点；轮刚体原点就是轮轴中心。
- 源模型总质量 **21.1031943 kg**；新弹簧零件质量也包含在内，没有另外虚构弹簧质量。
- 保留源零件网格作为可视几何。驱动轮使用半径 **60 mm**、宽约 **30 mm** 的圆柱碰撞体，8 个导轮使用约 **20 mm** 半径、**13 mm** 宽圆柱；其他零件按每个源网格建立凸包碰撞，未使用跨越多个零件的大包围盒。
- 这不是旧的细分盒体候选资产。当前先保留新 CAD 零件凸包，避免把新机构的安装几何再次粗略盒化。
- 与既有 Dogleg / V14 配置一致，articulation 自碰撞关闭，求解器为 12 次位置迭代、6 次速度迭代。此测试证明闭链和地面接触可运行，不代表已经验证所有真实机构自碰撞。

### 导轮接触规则

八个导轮真实名称为 `chassis_roller_1_link`～`chassis_roller_8_link`，
`.*_guide_link` 不匹配它们。现在 `env_cfg.py` 的 `chassis_roller_body_names`
明确列出八个名称，初始化时同时加入非期望接触和接触重置列表，
并检查传感器确实包含全部八个刚体、两份列表均覆盖它们；漏匹配会直接报错。

- 非期望接触：导轮接触力模长超过 **3 N** 时，按原有 `undesired_contact=-2`
  规则扣分。仍然是“是否存在非期望接触”的二值项，不按八个导轮重复累加。
- 接触重置：导轮接触力模长超过 **1 N** 时，纳入原有终止判定。
  沿用连续 **20 个控制步 / 0.4 s** 的终止持续判定，没有改成瞬时触地就重置。
- 只有两侧驱动轮属于原有期望轮地接触列表；导轮的碰撞几何和物理接触保留。
- 此修复在新启动的训练中生效，已运行的训练进程不会热更新。

推理诊断和逐导轮触发验证脚本：`scripts/diagnose_holepassleg_v2_contacts.py`。
它默认暂时使用旧接触列表评估旧 checkpoint，再用修复后的列表逐个验证八个导轮：

```bash
export TERM=xterm-256color
export PYTHONPATH="$PWD/source/agent_world:$PWD/source/agent_tasks:$PWD/source/agent_rl:$PWD"
/workspace/isaaclab/isaaclab.sh -p scripts/diagnose_holepassleg_v2_contacts.py \
  --headless --device=cpu \
  --checkpoint=/绝对路径/model_500_hpv2.pt \
  --output-dir=outputs/diagnostics/holepassleg_v2_roller_contacts
```

## 滑块零位、行程和弹力

XML 的两个滑块 `reference=0`，原文件未定义行程或弹力。安装几何来自 XML；机械限位及力曲线按用户确认的 Dogleg 实际腿长端点标定，阻尼及随机化保留 V14 配置。

| 项目 | 左侧 / 右侧 |
|---|---|
| 滑块关节 | `left_gas_spring_slider` / `right_gas_spring_slider` |
| XML 局部轴 | 约 `(-1, 0, 0)` |
| 零位世界轴 | 两侧均约 `(0.98941451, 0, -0.14511695)` |
| 正位移 | 两侧都是伸长，无需右侧反号 |
| XML 零位孔距的轴向投影 | 两侧均 157.885159 mm |
| 两个安装眼中心的三维距离 | 两侧均 158.082679 mm；含两安装眼沿铰链轴的偏置 |
| 最短腿长 / 最长腿长 | **109.5 / 397 mm**，以髋轴到轮轴的矢状面距离定义 |
| 机械位移限位 | **−1.823915～67.547048 mm**，保持 XML 的 q=0 定义 |
| 对应三维孔中心距 | 约 **156.261～225.571 mm** |
| 标定轴向压缩行程 | **69.370964 mm**，由新 XML IK 解出；比用户给出的约 69 mm 多 0.371 mm |
| 完全伸长 / 压缩端基准力 | **400 / 600 N，每侧** |
| 基础轴向阻尼 | **50 N·s/m**，不是转动关节的 N·m·s/rad |
| 力上限 / 速度上限 | 1000 N / 50 m/s，与 V14 弹簧执行器配置一致 |

默认线性力按实际端点标定，每一侧独立计算，单位 N（代码从生成的 `model.json` 读取完整精度，不使用下式四舍五入值）：

```text
compression = clamp(0.067547048489 - q, 0, 0.069370963987)  # q: m
F_gas = 400 + (600 - 400) / 0.069370963987 * compression + bias
F_total = F_gas - damping * qdot
```

每次重置为每侧独立采样 `bias ∈ [-50,50] N`。继承一般执行器增益随机化，并恢复 V14 的弹簧专用阻尼随机化项（默认 50 的 0.5～1.5 倍）。可选额外方向阻尼 `spring_settings['damping']` 保持 V14 的 `False`，因此不会重复叠加 300～800 的那组附加阻尼。

不含随机偏置和速度阻尼时，腿长 **397 mm 为 400 N/侧**，**109.5 mm 为 600 N/侧**，**110 mm 约为 599.84 N/侧**。零位 `q=0` 对应腿长 **125 mm**，不是气弹簧完全伸长位。基准气体力在端点外截断到 400～600 N，避免求解器瞬时越界时外推弹力。叠加随机偏置和速度阻尼后的实际合力允许超出该区间。

修改 `env_cfg.py` 的 `spring_settings['mode']` 为 `constant` 可切换恒力模式；参考值为 **240 N/侧**，同样叠加随机偏置和轴向阻尼。`linear_up/down` 都是**单侧气弹簧的力**，不是两侧合计，也不是关节力矩。

不再复制 V14 的 `[-15,65] mm` 滑块限位和 `60.76 mm` 力曲线参考点。机械端点与弹力标定均由用户给出的 Dogleg 腿长端点确定；XML 的零位、安装几何和滑块轴向保持原定义。

## 训练和重置

- 策略输入保持 **35 维**，动作保持 **6 维**：四个腿驱动位置目标、两个轮速目标。弹簧滑块和后安装铰链都是被动机构，不增加动作。
- 独立继承 Dogleg Flat-v0 的平地奖励、速度命令、延迟、质量/摩擦等随机化和 V14 PPO 参数。没有接入 Holepass 的跳跃课程，也没有启用旧的虚拟弹簧外力。
- 两个新增滑块各有零刚度执行器，运行时只施加气弹簧力和阻尼。后安装铰链不施加主动驱动力。
- 新模型的实际驱动轴方向和关节零位与旧 Dogleg 不完全相同。启动脚本采用随机初始化，不会误加载旧模型权重。
- 默认关节角全部为 **0 rad**，直接使用新 XML 的 **125 mm 腿长、腿角 0°**。去掉此前的 250 mm 默认姿态偏移，策略动作零值和关节位置观测也以 XML 零位为参考。坐标归一化仍保留：机体参考点位于髋轴中心，轮刚体原点位于轮轴中心。
- 随机腿长重置为 **12～34 cm**，普通随机和预设地面姿态两条重置路径都使用此范围；腿角继续继承 Flat-v0 的 **−90°～135°**。机械极限仍为 10.95～39.7 cm，不随重置采样范围改变。
- 机体高度目标在 **18～42 cm** 之间均匀采样，基准为髋轴附近的机体参考点，在当前平地任务中使用绝对 z 高度；不是机体底部离地距离，也不是腿长。它与上述重置腿长范围独立。
- 重置 IK 独立根据新 XML 求解，再把源相对角转换为两个机身驱动角：`rear_base = front_source + rear_source_relative`。表内保存每侧六个腿关节、弹簧后铰链角和滑块位移；整腿改变腿角时，前、后两个髋角都减去腿角。每次重置一起写入全部这些关节，不让弹簧保持旧位移再等待约束硬拉到位。
- 普通机体重置恢复 V14 姿态扰动：roll/pitch 各 **±0.15 rad**（约 ±8.6°），yaw **±3.14 rad**。预设地面姿态仍按原任务的规则覆盖相应根状态。
- 恢复 V14 初始速度扰动：四个驱动关节 **±π/2 rad/s**，两轮 **±50 rad/s**。被动腿关节和气弹簧辅助关节初速度仍为零；这是 V14 风格的驱动初速度扰动，不代表整条闭链的初始速度严格满足运动学约束，首次物理步由约束求解器协调。
- 云台 yaw 在每次重置时采样 **−π～π rad/s**，关闭继承的固定朝向控制，避免其覆盖旋转速度目标；pitch 目标继续为新模型的 0 rad。训练执行器仍为显式 PD，不增加策略动作维度。
- 几何 IK 表扩展为 **10.95～39.7 cm**，包括实际最短、最长机械位。这里的腿长是髋到轮轴的矢状面距离。高度目标仍按原任务定义控制机体参考高度，不等同于腿长。

四个腿驱动的目标角裁剪是控制命令层的 `clamp`：
`q_target = clamp(action_scale * action, -200°对应弧度, +200°对应弧度)`，其中当前 `action_scale=0.5 rad`，所有默认关节角为零。
已关闭继承的相对默认姿态限幅中心平移；保留绝对软件角度限幅。完整检查域（109.5～397 mm、腿角 −90°～135°）的前髋最小角约 −194.17°，因此不能直接缩回绝对 ±180°。
它约束发送给 PD 电机的目标角，既不是关节实体硬挡块，也不是直接限制腿长；气弹簧滑块的机械位移限位独立存在。
此前使用旧后髋相对坐标或 250 mm 动作偏移的 checkpoint 动作含义不同，当前脚本从零初始化，不自动加载它们。

### v1 虚拟气弹簧的参考关系

普通 Holepass-v1 没有开启气弹簧；JumpRefine 默认开启虚拟气弹簧，在大腿、小腿安装孔施加等大反向轴向力。
旧模型采用孔距 `d`（单位 mm）计算静态基准力：
`F = 400 + 200 * clamp((224 - d) / 70, 0, 1)` N/侧，再叠加每回合 ±50 N 偏置和速度阻尼。
用 v1 旧 XML、原 IK 表及其实际安装孔局部坐标换算，腿长和基准力约为：

| 腿长 | 安装孔距 | v1 基准力/侧 |
|---|---|---|
| 130 mm | 159.821 mm | 583.37 N |
| 200 mm | 171.590 mm | 549.74 N |
| 250 mm | 182.821 mm | 517.65 N |
| 300 mm | 196.024 mm | 479.93 N |
| 340 mm | 207.818 mm | 446.23 N |
| 390 mm | 223.957 mm | 400.12 N |

力随安装孔距线性变化，随腿长的变化不是严格线性；旧配置并没有按 109.5 / 397 mm 腿长端点校准，这与 v2 的实体滑块端点标定有区别。

## 实测与复现

`usd_files/holepassleg_v2/verification.json` 保存单环境实际 PhysX 结果：

- 最近一次包含生产域随机化的检查：50 次完整随机重置，腿长均处于 12～34 cm，最大闭链误差约 **0.00020 mm**；已确认机体姿态、驱动/轮初速度和正负云台旋转目标均被采样。
- XML 全零默认姿态校核闭链，轮轴相对机体 z 为 **−0.125 m**。另用 250 mm 的显式关节命令作接触/动态保持测试，后者不再是动作零值参考。
- 单独检查 109.5、110、397 mm 腿长在多个腿角下的闭链、轮轴目标、滑块位移和基准弹力；检查 PhysX 实际机械限位与标定值相符，并验证力曲线两端及中点为 600 / 500 / 400 N。
- 两侧滑块增加 1 mm，三维孔距均增加约 **0.9988 mm**；轴向投影增加 1 mm。孔距三维导数略小于 1 是安装眼沿铰链轴偏置所致。
- 恒力 240 N 下，速度 −0.1 / 0 / +0.1 m/s 对应实际输出 **245 / 240 / 235 N**，核对阻尼方向。
- 第二髋修复后，1000 个 5 ms 物理步、250 mm 显式工作姿态保持测试最大动态闭链误差约 **1.16 mm**（启用生产域随机化）；左右驱动轮均有地面接触。测试没有使用训练好的平衡策略。
- 逐连接复测确认全局峰值来自 `right_calf_coupler_closure_minus/plus`，发生于 0.010 s；该连接最终误差约 0.936 mm，左侧对应连接最终约 0.999 mm。因此存在持续约 1 mm 的动态约束偏差，不能仅归为启动瞬时冲击。气弹簧前安装眼峰值左约 0.248 mm、右约 0.079 mm，最终均约 0.003～0.004 mm。
- 误差按每个连接两侧局部锚点通过刚体 link 位姿转换到世界坐标后求欧氏距离。报告保存逐连接的最大值、均值、95 百分位、峰值时间、0.5 s 后统计及最终值。当前脚本的 5 mm 断言仅是粗略加载/脱链检查阈值，不是机构精度验收标准；通过此断言不意味着上述持续偏差已解决。
- 完整训练入口另以 2 个环境完成 1 轮 PPO，默认事件随机化、策略 35→6、优化器更新均正常。测试日志位于独立的 `logs/rsl_rl/holepassleg_v2/`，不是有效训练策略。

单环境图形手动检查（默认 CPU 物理；使用临时原生 Drive 覆盖层，气弹簧仍被动施力；关闭窗口退出）：

```bash
cd /root/gpufree-data/wheeled-legged_RL
./scripts/view_holepassleg_v2.sh
# 建议悬挂机身检查关节，避免未训练的机体平衡影响观察：
./scripts/view_holepassleg_v2.sh --fixed-base
```

选中 `/World/envs/env_0/Robot/joints/left_front1_joint`，或同组的
`left_rear1_joint`、`right_front1_joint`、`right_rear1_joint`。
在 Property 的 **Drive → Angular** 中修改 **Target Position**，单位为度。
初始 Stiffness=60、Damping=2、Max Force=40 N·m；仅修改刚度、阻尼而不改变目标角不会发出新的运动目标。
查看脚本会读取这些属性并同步给原生 PhysX 驱动，不再每帧写回中立位。
其他腿关节和气弹簧安装关节保持被动，不用于手动驱动。

训练仍使用原来的 IdealPD 执行器；手动查看中的原生 Drive 仅在临时 USD 覆盖层里启用，不修改生产训练资产。
此前 `verify_holepassleg_v2.py --hold-window` 是持续中立位保持测试，不用于界面手调。
第二髋修复后的手动路径已通过 CPU 固定机身测试：分别修改左前、左后驱动目标，二者均出现明显运动，最大闭链误差约 **1.15 mm**；同时确认第二髋父刚体是机身。
重复测试命令如下，结果写入 `usd_files/holepassleg_v2/manual_verification.json`：

```bash
./scripts/view_holepassleg_v2.sh --headless --self-test
```

只进行无图形检查：

```bash
cd /root/gpufree-data/wheeled-legged_RL
export TERM=xterm-256color
export PYTHONPATH="$PWD/source/agent_world:$PWD/source/agent_tasks:$PWD/source/agent_rl:$PWD"
/workspace/isaaclab/isaaclab.sh -p scripts/verify_holepassleg_v2.py \
  --headless --device=cuda:0 --steps=1000
# 包括生产配置的姿态/关节速度扰动、云台旋转采样及域随机化：
/workspace/isaaclab/isaaclab.sh -p scripts/verify_holepassleg_v2.py \
  --headless --device=cuda:0 --training-resets --steps=1000
```

新资产独立平地训练，启动脚本默认 **16384 环境、6000 轮、无图形、随机初始化**；每轮每环境 24 步，共采集 **393216 条样本**。脚本不会自动启动，需手动执行：

```bash
cd /root/gpufree-data/wheeled-legged_RL
./scripts/start_holepassleg_v2_training.sh

# 例：临时覆盖并行数：
NUM_ENVS=1024 ./scripts/start_holepassleg_v2_training.sh
# 图形训练示例：
NUM_ENVS=512 HEADLESS_MODE=false ./scripts/start_holepassleg_v2_training.sh
```

### 伸缩腿与落地预训练

`Robotics-Dogleg-Holepass-HeightResponse-v2` 使用 35 维策略观测和 6 维动作。
启动脚本加载 `model_4500_yaw01.pt` 的权重和优化器，从第 0 轮计数。
训练记录以 `hpv2-height-landing` 标识，checkpoint 后缀为 `_hland.pt`。

```bash
./scripts/start_holepassleg_v2_height_response_training.sh
```

| 起始迭代 | 课程 |
| ---: | --- |
| 0 | 平地，开放高速前后移动和两档小陀螺 |
| 1000 | 从合格样本抽 10%，每次独立抽取 26～34 cm 的机身目标高度，保持约 0.67～1 s |
| 1500 | 继续抽简单档，新增 20% 进阶档，每次独立抽取 18～42 cm 的机身目标高度，保持约 0.50～0.67 s |
| 2500 | 约 30% 的重置加入 V14 风格空中落地 |
| 4000 | 在剩余重置中抽 15%，零速站稳 35～42 cm 后切到 18 cm，双轮离地后使用落地奖惩 |

高度阶跃从运行至少 2 秒的普通或零速命令中抽取，要求 `|vx| ≤ 1 m/s`、`|wz| ≤ 1 rad/s`。
每次实际阶跃后前 0.16 s 按步给分。每步分数为初始绝对误差减去当前绝对误差，
除以初始误差和 4 cm 中较大者，下限为 0。奖励权重为 +1.5。
三档任务保留平地的俯仰和横滚正立奖励，以及俯仰、横滚角速度惩罚。
与 V14 Flat-v1 一致，进入 `Airborne` 状态后将速度相关俯仰姿态惩罚
`flat_orientation_y_v` 置零，退出该状态后恢复。
预训练将该项的 `orientation_y_sigma` 设为 5.0，使接地时的俯仰惩罚随前后指令速度增大而缓慢减弱。
云台 pitch 采用 V14 Flat-v1 的关节位置跟踪，目标取本资产在底盘水平时的支架水平角
`−0.008379 rad`，重置时同步设置闭链连杆角度。云台 yaw 每次重置在 `−π～π rad/s` 抽取
关节速度目标，并在本回合内跟踪该目标。

TensorBoard 中的 `HeightCurriculum/early_mean_abs_error_m` 统计早期窗口误差。
和 `HeightCurriculum/early_active_fraction` 一起看。落地阶段记录
`LandingCourse/air_reset_command_active_fraction`，高姿态阶段记录切换、离地和重新接地。

重新生成资产（只有更换源 XML 或转换逻辑时需要）：

```bash
cd /root/gpufree-data/wheeled-legged_RL
# 系统 Python 需有 mujoco、numpy、scipy：
python3 scripts/prepare_holepassleg_v2.py
export TERM=xterm-256color
/workspace/isaaclab/isaaclab.sh -p scripts/build_holepassleg_v2_usd.py
```

转换中间文件 `model.json` 包含源 XML SHA-256、关节锚点、惯量、闭链和几何 IK 验证数据；`model_data.npz` 保存编译后的网格和 IK 表。USD 是自包含的 `holepassleg_v2.usdc`，运行训练不依赖 MuJoCo 包。
