# Windows MuJoCo 3v3 deployment

该目录仅保留在当前电脑。仿真和键盘遥操作运行在两个独立终端中，两个进程通过 `127.0.0.1` UDP 通信。默认策略为仓库内的 `holepassleg-v2-2500-mjump.onnx`，在 MuJoCo 进程内按 50 Hz 推理。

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

启动前可运行以下检查：

```bat
windows_mujoco_deployment\run_windows_mujoco.bat --headless-smoke
windows_mujoco_deployment\run_windows_mujoco.bat --viewer-smoke
```

脚本默认激活 `mujoco` Conda 环境。选择 `--policy-backend c` 时，仿真端会用 MSYS2 UCRT64 GCC 编译量化 C 策略 DLL。`policy.dll` 写入系统临时目录，工程目录不保存编译产物。腿部观测、动作和低姿态目标均遵循训练关节顺序：左前、左后、右前、右后。策略输入遵循 Holepass-v2 部署缩放，机身角速度乘 0.5，策略观测按 ±100 限幅；关节 PD 输出按腿部 ±40 N·m、轮部 ±5 N·m 限幅。云台 pitch 使用世界坐标的水平视线目标，增益为 Kp=50、Kd=1.5，输出力矩限幅 ±10 N·m。Windows 启动时会给腿部连杆网格启用相互碰撞，MJCF 不含显式排除对，并关闭 MuJoCo 的父子体碰撞过滤。

## STM32 USB 硬件在环推理

控制板烧录 `gcc-hil` 固件后，给启动脚本传入控制板实际枚举的 COM 口，例如 `run_windows_mujoco.bat --usb-port COM24`。策略改由 STM32 按 50 Hz 推理，MuJoCo 继续推进 500 Hz 物理仿真。需要在 `mujoco` 环境安装 `pyserial`。USB 帧格式和往返测试见仓库 `c/STM32H7_TEST.md`。
