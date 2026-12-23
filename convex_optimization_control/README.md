本目录提供轮足机器人站立稳姿用的凸模型预测控制器。模型预测控制（MPC）每个周期预测未来状态并求解当前力矩。默认模式先运行现有强化学习（RL）策略 6 s 建立 MuJoCo 站立参考，再用该参考附近的动作响应生成线性反馈。MPC 运行时由线性反馈提供名义动作，OSQP 凸二次规划求解器每 20 ms 求解一次 16 步预测，并输出髋关节和车轮的增量力矩。

预测状态包含基座位姿与速度、四个腿驱动关节位置与速度、两个车轮角速度，共 22 维。优化变量为四个腿驱动关节和两个车轮的增量力矩，边界分别为 ±10 N·m 与 ±5 N·m，MuJoCo 执行前仍按模型执行器限值裁剪总力矩。MuJoCo 模型文件（MJCF）在站立参考点附近按 20 ms 步长线性化，每个状态分量分别施加正负小扰动，再用一步状态响应差计算中心差分。代价同时约束俯仰、位置、速度和控制量。

每次求解使用线性离散动力学 `x[k+1] = A x[k] + B u[k] + c`，最小化 `Σ(x[k]ᵀQx[k] + u[k]ᵀRu[k]) + x[N]ᵀQf x[N]`，并满足上述力矩边界。控制器只施加最优序列的第一步，下一周期从 MuJoCo 新状态重新求解。

控制目标是当前策略站立点附近的定点稳姿，验证范围覆盖 0.25 rad 俯仰扰动。预测模型在轮子与地面保持同一接触关系的站立点附近有效，接触切换、跳跃和复杂地形步态需要单独建立相应的模型与约束。默认先读取工程内的 Windows MuJoCo 部署模型，该文件缺失时读取标准部署资源目录。运行环境需要 `mujoco` Conda 环境、MuJoCo、NumPy、SciPy、OSQP，以及 Windows 部署目录使用的 GCC。

```powershell
conda activate mujoco
python -m pip install -r wheeled-legged_RL/convex_optimization_control/requirements.txt
python wheeled-legged_RL/convex_optimization_control/mpc_control.py --verify --perturb-pitch 0.25 --duration 8
python wheeled-legged_RL/convex_optimization_control/mpc_control.py --viewer --perturb-pitch 0.25 --duration 8
```

本机已在 MuJoCo 实时查看器中完成 8 s、0.25 rad 初始俯仰扰动验证。末秒俯仰误差峰值为 0.00147 rad，俯仰角速度均方根为 0.000131 rad/s，高度误差均方根为 0.000165 m，前向速度误差均方根为 0.0135 m/s。400 次 QP 求解全部成功，平均耗时 0.335 ms，验证通过。

`--baseline rl` 会在 MPC 运行期间直接调用现有策略。`--baseline linearized_rl` 使用站立参考点处得到的线性策略反馈，作为默认名义输入。验证结果写入 `validation.csv` 和 `validation_summary.json`。验证门槛检查末秒俯仰误差峰值、俯仰角速度均方根、高度误差均方根、前向速度误差均方根、力矩边界和求解器状态。
