# Windows MuJoCo 3v3 deployment

## V3 裸骨架平地 3000 轮

键盘仿真和遥控 HIL 均从场地中心 `(6.0, -4.0) m` 出发，默认视角对准中心，复位后回到该位置。

在仓库根目录执行下列命令之一。默认使用 [RMUL 2027 3V3 场地](../RMUL2027_Arena/scene.xml)，保留高台、动态地胶摩擦和 120 颗弹丸。第一条直接编译 [STM32 底盘工程的量化 C 策略](../c/chassis/algorithm/policy.c)，第二条切换到 [裸骨架 ONNX](../checkpoints/holepassleg_v3/hpv3-frame-flat-3000.onnx)。两条命令均在电脑上运行，无需连接控制板。

```bat
scripts\run_v3_frame_3000.bat
scripts\run_v3_frame_3000.bat --policy-backend onnx
```

启动后在键盘窗口按 **2** 进入 PREPARE，松开运动和高度键，等 **READY** 后按 **3** 切入 RL。提前按 3 会保持收腿，须重新按 2 收稳再按 3。W/S 前后，A/D 转向，T/G 调整高度，0 退回 IDLE，X 退出。键盘首次启动暂停在中立姿态，等待按 2。

3000 轮启动器默认启用 `--deploy-live`。控制和物理步长为 1 ms，策略周期 20 ms。[控制适配层](live_control.c)直接复用底盘的遥控指令更新、收腿与卸力、髋 PD 和轮 PI。[接管逻辑](live_entry.py)要求四髋目标归零、髋速绝对值不超过 0.2 rad/s、按减速比换算的电机转速绝对值不超过 5 rpm、指令回中，连续满足 250 ms。READY 只表示满足切档条件，不检查绝对腿长或车身倾角。首帧按 1 ms 后生效模拟，六路动作同时进行 16 ms 三次曲线过渡，历史使用原始网络输出。PREPARE 正常退回 IDLE 时受控卸力，RL 直接退下时指令清零。仿真保留裸骨架 IDLE 气弹簧缓冲，未模拟实车 CAN 故障和任务抢占。

两条命令均可追加 `--headless-smoke` 运行 10 秒闭环及卸力检查。启动器选用训练质量区间 10.5～11 kg 的中点 10.75 kg，启用辨识髋响应、轮端模型和轮速 PI。追加 `--no-balls` 只移除弹丸。仅显式传入 `--flat-ground` 才会把场地替换为固定摩擦系数 0.70 的无障碍平地。模型名称中的 flat 指训练阶段。复现命令和误差见 [V3 部署记录](../c/STM32H7_TEST.md)。

[3000 轮遥控 HIL](../scripts/run_v3_frame_3000_rc.bat) 需要支持接管握手的新版 `policy-usb`。实车 `deploy-live` 镜像不提供 USB 推理。旧的 `run_v3_frame_500.bat` 在本地 C 模式使用归档的 500 轮策略，可用于对照。

## 原有 V2 和 3V3 场地入口

默认载入仓库根目录的 [RMUL 2027 3V3 场地](../RMUL2027_Arena/README.md)，从红方补给区 (0.6, −1.0) m 出发。Windows 仿真启用场地自带的 12 区动态摩擦，ROS 2 原生 MJCF 使用静态分区。默认保留 120 颗弹丸，追加 `--no-balls` 可移除。

保留车体、去掉云台和四面装甲及其安装件时，运行 `run_windows_mujoco.bat --policy-backend c --chassis-only --no-balls`。车架、电池、超电、滚轮和供弹机构保留。装甲惯性已合并到车体，默认按每面含安装件 0.20 kg、距中心约 0.25 m 的点质量扣除，估算整机 16.83 kg。`--chassis-only 0.25` 表示每面扣除 0.25 kg。首次启动等待键盘端按 3 接管。移除 `--no-balls` 可启用弹丸。该模式和 `--bare-frame` 互斥。

可选骨架版使用 `run_windows_mujoco.bat --policy-backend c --bare-frame 11 --no-balls`。省略 `--policy-backend c` 使用 ONNX。数字是含双腿、轮子和髋电机的总质量（kg）。模型移除云台、供弹和外围滚轮，保留髋电机及腿部机构，用简化板件代替车身。骨架质心和惯量为估计值。首次启动暂停在中立姿态，键盘端按 3 开始，A/D 直接指令底盘转向。之后按 0 仍完全卸力，可能倒地。省略 `--bare-frame 11` 恢复完整车体。

仿真和键盘遥操作运行在两个独立终端中，两个进程通过 `127.0.0.1` UDP 通信。默认策略为仓库内的 `holepassleg-v2-2500-mjump.onnx`，在 MuJoCo 进程内按 50 Hz 推理。

先启动仿真终端：

```bat
windows_mujoco_deployment\run_windows_mujoco.bat
```

如需运行现有量化 C 策略，向启动脚本传入：

```bat
windows_mujoco_deployment\run_windows_mujoco.bat --policy-backend c
```

默认 ONNX 模型位于 `mujoco_3v3_deployment/src/controllers/template_ros2_controller/policy/parallel/holepassleg-v2-2500-mjump.onnx`，推理使用 CPUExecutionProvider。`mujoco` Conda 环境需安装 `onnxruntime`。可用 `--onnx-model <模型路径>` 覆盖默认模型。`run_windows_mujoco_onnx.bat` 仍可作为显式选择 ONNX 后端的入口。

再打开第二个 CMD 终端，启动键盘控制：

```bat
windows_mujoco_deployment\run_windows_keyboard.bat
```

键盘进程读取部署工程的 `keyboard_teleop_params.yaml`，使用 Windows 按键轮询替代 ROS 终端输入，并将控制命令发给仿真进程。步进/连续模式、速度限幅、加速/减速率、状态切换和 Holepass-v2 地图启动器的高度参数覆盖沿用原遥操作设置。

按 `0/1/2/3` 切换 IDLE、RECOVERY、PREPARE、RL。`P` 请求随机倒地恢复，`I` 使用训练 IK 表设置空中姿态，`J` 触发与 Ubuntu `JUMP55` 对应的 0.55 m 单次跳跃，`Space` 触发 `JUMP80` 单次跳跃。两种跳跃都会在检测到腾空和下落后收腿，首次双轮着地后退出跳跃策略模式，保持 0.20 m 稳定落地目标，再恢复原高度。`K` 切换低姿态，`B` 切换旋转。`R` 恢复默认高度，`X` 退出键盘进程。`W/S` 控制前后速度，`A/D` 控制云台偏航，云台与底盘通过策略偏航观测跟随。T/G 调整高度目标。MuJoCo 窗口中的鼠标控制自由相机。

UDP 与跳跃逐物理步诊断默认关闭，避免高频 JSONL 采样拖慢实时仿真。需要诊断时追加 `--jump-monitor`；指定 `--jump-monitor-log <路径>` 也会启用采样。

启动前可运行以下检查：

```bat
windows_mujoco_deployment\run_windows_mujoco.bat --headless-smoke
windows_mujoco_deployment\run_windows_mujoco.bat --policy-backend c --headless-smoke
windows_mujoco_deployment\run_windows_mujoco.bat --viewer-smoke
```

脚本默认激活 `mujoco` Conda 环境。选择 `--policy-backend c` 时，仿真端会用 MSYS2 UCRT64 GCC 编译量化 C 策略 DLL。`policy.dll` 写入系统临时目录，工程目录不保存编译产物。腿部观测、动作和低姿态目标按模型左 front1、左 rear1、右 front1、右 rear1 排列，对应实物左后、左前、右后、右前。策略输入遵循 Holepass-v2 部署缩放，机身角速度乘 0.5，策略观测按 ±100 限幅。V3 裸骨架策略前四维动作各乘 0.5 得到关节目标角，单位 rad，按训练配置裁剪至 ±200°。髋部 PD 使用 Kp=120、Kd=2.5，每轴限幅 ±40 N·m。云台 pitch 使用世界坐标的水平视线目标，增益为 Kp=50、Kd=1.5，输出力矩限幅 ±10 N·m。

ONNX 和量化 C 默认使用辨识后的轮轴惯量、黏性阻尼、库仑摩擦、驱动延迟和低通，以及台架整定的轮速 PI 与摩擦前馈。参数与 Isaac Lab 共用 `source/agent_world/agent_world/assets/holepass_wheel_params.py`。MuJoCo 以 500 Hz 处理接触和被动阻力，轮端每个物理步内部执行两次 1 ms 控制，按训练配置限流 ±20 A。IDLE 清空积分和驱动历史，保留被动阻力。启动时追加 `--legacy-wheels` 可恢复原轮轴和 ±5 N·m 速度 P 环，追加 `--no-balls` 可移除弹丸。两项可同时使用。

ONNX 和量化 C 共用 `mujoco_3v3_deployment/src/resources/robot_descriptions/holepassleg_v2/` 下的地图 MJCF、复位 IK 表和 `xacro/ros2control.xacro` 气弹簧参数。Windows 端保留模型的被动关节限位、同侧腿内部及腿与机身的碰撞规则和相邻连杆等排除对。气弹簧静推力随伸展从 650 N 降至 450 N，Windows 和 ROS 2 的黏性阻尼均为 50 N·s/m，与 V3 整车平地训练的标称值一致。Holepass-v2 训练按侧独立施加 ±50 N 静推力偏置，覆盖 400～700 N。量化 C 后端仍编译 `windows_mujoco_deployment/policy/policy.c`。

每侧气弹簧另有密封摩擦项 `-40 * tanh(v / 0.01)` N，滑块伸展速度 v 的单位为 m/s。Windows 和 ROS 2 使用固定 40 N，Holepass-v2 训练环境每次复位对每侧独立均匀采样 30～50 N，阻尼以 500 N·s/m 为基准随机化至 400～600 N·s/m。

默认轮速控制与 STM32 部署固件一致，每毫秒按轮端 rpm 计算 PI、固定标称摩擦前馈、抗饱和及 20 A 电流量化。Windows 对比脚本与主程序共用 WheelDrive，ROS 2 在 hardware_pd_vel 模式使用同一控制律。仿真另外计算电流延迟、一阶低通和轴承阻力。只有训练时随机化左右轮实际参数，前馈不跟随随机值。

四个髋关节默认使用 H 执行器模型。Windows 和 ROS 2 共用 [ros2control.xacro](../mujoco_3v3_deployment/src/resources/robot_descriptions/holepassleg_v2/xacro/ros2control.xacro) 中四个 `drive_joint` 的 `delay_s` 和 `tau_s`，单位为秒。参数按模型关节名读取，避免受策略轴序影响。

| 模型关节 | 物理髋关节 | 纯延迟 ms | 一阶时间常数 ms |
|---|---|---:|---:|
| 左右 `front1_joint` | 后髋 LR、RR | 3.4383 | 5.6076 |
| 左右 `rear1_joint` | 前髋 LF、RF | 3.7149 | 5.3568 |

参数来自右腿悬空伸缩指令到 CAN 力矩反馈的三档联合辨识。左髋暂用同位置右髋参数。此处将 H 作为机械施力模型，尚未通过独立输出轴力矩标定。每个物理步先将指令力矩限至 ±40 N·m，再施加一次纯延迟和单位增益一阶响应。延迟保留小数步，按整步平均力矩驱动 MuJoCo。模型由运行时执行，单独加载 MJCF 不会执行这段逻辑。

键盘按 `0` 或 DR16 的 S0 拨到下档进入 IDLE，腿、轮和云台电机卸力。仅在裸骨架 IDLE 期间，仿真对气弹簧伸展增加单向缓冲，推力随滑杆伸速线性减小，到 80 mm/s 时降为零。静止和压缩时保留原推力。PREPARE、RL 和整车模型使用原气弹簧参数。缓冲只减小卸力时的弹起，不提供平衡控制，也不改变实车弹簧。

髋执行器在卸力、复位或切换到预设恢复姿态时清空历史指令。`--headless-smoke` 按所选后端执行 10 秒控制测试，再分别从 RL 末态和初始姿态卸力 5 秒，报告车身向上峰值速度，检查电机力矩、腿长和滑块行程。测试允许软限位瞬态偏差 1 mm。

## 3v3 弹丸测试

默认地图在出生点前方 0.37～1.37 m 放置 120 颗可滚动的黄绿色弹丸。按 `3` 进入 RL 后沿初始方向按 `W`。先是左轮、右轮各一颗，再是两轮并排的一对和两侧的散弹区。前 12 颗位置不变，另 108 颗在台阶前按固定随机种子分散铺开。车身偏航可能使后面的弹丸偏离轮迹。MuJoCo 窗口按退格键复位整场。用 `--no-balls` 启动无弹丸对照，支持两个策略后端。

```bat
windows_mujoco_deployment\run_windows_mujoco.bat --headless-smoke
windows_mujoco_deployment\run_windows_mujoco.bat --headless-smoke --no-balls
```

两次均可追加 `--policy-backend c`。比较前 2 秒直行期间的轮弹接触编号和机身相对出生点的最大横向偏移。该指标包含偏航、倾斜和打滑的共同影响。

依据《RoboMaster 2026 机甲大师超级对抗赛比赛规则手册》V1.3.0 第 4.6.2 节，采用直径 16.8 mm、质量 3.2 g 的球体。实物为 TPU，邵氏硬度 90±5 A。模型用刚性球和软接触近似，涉及弹丸的滑动摩擦系数 0.65、扭转和滚动摩擦参数 0.0002 m 和 0.00008 m 及接触软硬度均为估计值，尚未用实物标定。原轮地摩擦不变。位置和接触参数由 `mujoco_3v3_deployment/scripts/prepare_holepassleg_v2_map_scene.py` 生成。

## STM32 USB 硬件在环推理

控制板烧录新版 `policy-usb.hex` 后，双击 [V3 遥控器 HIL 启动器](../scripts/run_v3_frame_3000_rc.bat)。实物输入仅使用 DR16。S0 下、中、上档分别执行 IDLE、PREPARE、RL。RL 中 S1 上拨伸长、下拨缩短、回中保持。初始目标 220 mm，范围 180～350 mm，每帧最多调整 2 mm，50 Hz 下为 100 mm/s。其余档位保持当前目标，不用拨轮。

左杆纵向控制前进和倒车，指令上限为 ±1.5 m/s。满杆从零加到上限约 1 秒，回中从上限减到零约 0.5 秒，反向时先减到零再加速。切出 RL 或遥控失联时立即清空线速度指令。

S1 调节 V3 策略的机身高度指令，实际髋轴到轮轴的距离还受轮半径、姿态和地形影响。三个模式均按 50 Hz 轮询，遥控失联时暂停。S1 中档，摇杆回中，S0 中档等 READY 后再上拨。板端仅在通过接管检查后推理。电脑提供惯导反馈、关节状态和上一帧动作，V3 3000 的 MuJoCo 按 1 kHz 推进，帧间保持最近一次遥控状态。需要在 `mujoco` 环境安装 `pyserial`。详见 [输入映射及 USB 往返测试](../c/STM32H7_TEST.md#usb-硬件在环)。
