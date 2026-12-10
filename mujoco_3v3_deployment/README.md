# WheelBipe ROS 2 Sim2Sim / Sim2Real

26 赛季轮腿步兵强化学习的 ROS 2 / `ros2_control` 策略部署框架。仓库提供一条可直接运行的 normal-only 链路：读取机器人状态，构造 35 维观测，通过 ONNX Runtime 在 CPU 上推理 6 维动作，并通过统一的 `ros2_control` 接口驱动 MuJoCo 或真机硬件。

## Sim2Sim / Sim2Real 一键切换架构

策略、35D 观测、6D 动作、FSM、ROS topic、Keyboard 和 Xbox 都与执行后端解耦。Sim2Sim 与 Sim2Real 只在 `ros2_control` hardware plugin 层切换：默认命令运行 MuJoCo，增加 `--real` 即切到单串口真机驱动，无需修改控制器、重新导出 ONNX 或维护两套上层控制代码。

## 支持范围

| 项目 | 当前支持 |
| --- | --- |
| 系统 | Ubuntu 24.04 x86_64 |
| ROS | ROS 2 Jazzy |
| 仿真 | MuJoCo 3.5.0，GUI / Headless |
| 推理 | ONNX Runtime CPU（Jazzy vendor 1.24.3；兼容 API 20/24） |
| 策略合同 | 兼容单输入 `obs`：`float32[1,35]` 或可选 `float32[1,38]`；单输出 `actions`：`float32[1,6]` |
| 控制输入 | 仿真自动进入 RL、Keyboard、Xbox evdev、真机普通 DT7 |
| 策略模式 | 35D 旧模型保持 normal-only；38D 模型可在索引 28–34 报告 StepUp 激活与状态时间 |
| 后端切换 | `./scripts/demo.sh` 为 MuJoCo；`./scripts/demo.sh --real` 为单串口真机 |

## 快速开始

安装 ROS 2 Jazzy 后，在仓库根目录执行：

```bash
./scripts/bootstrap.sh
./scripts/build.sh
./scripts/demo.sh
```

无界面运行 10 秒：

```bash
./scripts/demo.sh --headless --duration 10
```

真机一键启动（默认 `/dev/wheelbipe_h7`，普通 DT7 输入，且不会自动进入 RL）：

```bash
./scripts/check_real.sh
./scripts/demo.sh --real
```

临时串口路径可用 `--serial-port /dev/ttyUSB0` 覆盖。真机使用 Keyboard 时执行 `./scripts/demo.sh --real --no-dt7`；使用 Xbox 时执行 `./scripts/demo.sh --real --xbox`。首次运行前必须完成 udev/权限配置并阅读 [DEPLOY.md](DEPLOY.md) 的真机安全边界。

Xbox 控制：

```bash
./scripts/check_xbox.sh
./scripts/demo.sh --xbox
```

键盘控制需要两个终端。第一个终端保持仿真运行：

```bash
./scripts/demo.sh
```

第二个终端执行：

```bash
source setup_ros_domain.bash
ros2 run keyboard_teleop keyboard_teleop_node --ros-args \
  --params-file src/tools/keyboard_teleop/config/keyboard_teleop_params.yaml
```

`0/1/2/3` 切换 INIT/IDLE/PREPARE/RL，`w/s` 控制前进速度，`a/d` 控制偏航角速度，`t/g` 调整高度。

依赖安装、离线部署和故障处理见 [DEPLOY.md](DEPLOY.md)；35D 索引、动作语义和所有公开参数见 [PARAMETERS.md](PARAMETERS.md)。

## Dogleg MuJoCo 模型

部署仓库已包含 Dogleg 的 MuJoCo XML、全部 STL 网格、六关节策略接口和标定中性零位。模型资源位于
`src/resources/robot_descriptions/dogleg/`；中性关节角同时写入 Dogleg Xacro 的初始状态和
`src/controllers/template_ros2_controller/config/dogleg_controller_parameters.yaml`，观测中的关节位置按
`joint_pos - default_dof_pos` 构造，与 Isaac Lab 训练保持一致。
MuJoCo 启动时还会读取 XML 中的 `dogleg_neutral` keyframe，给被动连杆写入同一组闭链中性角，避免只初始化四个驱动关节造成机构瞬间跳变。

构建后可直接启动 Dogleg 仿真：

```bash
export WHEELBIPE_RL_MODEL_PATH=/absolute/path/to/dogleg_policy.onnx
./scripts/demo.sh --dogleg
```

### Dogleg 粗糙地形测试场景

部署仓库还提供一个固定的 MuJoCo 测试场景，用于观察策略在不同障碍上的动作：

```bash
export WHEELBIPE_RL_MODEL_PATH=/absolute/path/to/dogleg_policy.onnx
./scripts/demo.sh --dogleg --rough
```

场景沿 X 方向分开布置，其他区域是普通平面：

- `x=-6 m`：6 m × 6 m 确定性起伏高度场，起伏高度约 0.02–0.12 m；
- `x=2.5 m`：30°、宽 3 m、升高 0.4 m 的斜坡，坡长约 `0.693 m`，顶部平台约 2.5 m × 3 m；
- `x=9 m`：6 m × 2 m、顶面高 120 mm 的台阶。
- `x=16 m`：6 m × 2 m、顶面高 200 mm 的高台，用于验证大高度差 StepUp。

机器人从原点 `x=0` 的普通平面出生，三块测试地形分散在原点两侧，不会一启动就压在斜坡或凸台里。

资源是 `src/resources/robot_descriptions/dogleg/mjcf/scene_dogleg_rough.xml` 和同目录 `meshes/rough_6x6.png`。它们是部署验证用的固定场景，不是 Isaac Rough 的逐地形复刻；Isaac 的地形由训练时的程序生成器随机/课程生成。`--rough` 仅改变 MuJoCo 场景，不改变策略观测或控制接口。

如果只想启动平地，继续使用 `./scripts/demo.sh --dogleg`；无窗口测试可追加 `--headless`。

粗糙场景的 Dogleg 启动会自动开启 MuJoCo 地形预览。bridge 在左右轮下方以及轮子沿机体当前前后方向
`0.50 m` 处发射向下射线，并发布：

```bash
ros2 topic echo /dogleg/terrain_stepup_scan
```

控制器按最小阈值 `0.12 m` 处理前方地面高度时间差，达到该阈值的高度差都触发 StepUp，将高度命令增加
`0.16 m` 并保持 `2 s`，有效高度上限为 `0.40 m`，不再使用 `0.14 m` 的墙体截止判断。当前已有的 35D
策略仍按 `35 -> 6` 运行；如果导入 38D 策略，控制器会在 35D 基础上追加机体坐标系线速度，并在控制模式位中报告
StepUp 激活和归一化状态时间。无论加载哪一种模型，都可以从扩展调试话题查看线速度和 StepUp 标志：

```bash
ros2 topic echo /dogleg/template_ros2_controller/rl_network_input_extended
```

当前场景中的 `120 mm` 台阶用于验证 StepUp 高度抬升，`200 mm` 高台用于验证大高度差 StepUp；控制器对射线浮点误差保留
`1e-6 m` 容差。

可同时查看策略收到的高度命令（第 4 个命令值已按策略缩放）：

```bash
ros2 topic echo /dogleg/template_ros2_controller/rl_network_input
```

策略必须是部署合同要求的 `float32[1,35] -> float32[1,6]` 或可选的
`float32[1,38] -> float32[1,6]` ONNX。未设置模型路径时，脚本使用仓库内置 Dogleg Rough 35D 模型
（如果该文件存在），仅用于检查 MuJoCo/ROS 连接，不代表训练策略已经适配全部地形。

## 数据流

```mermaid
flowchart LR
    A[公开训练框架<br/>wheeled-legged_RL] -->|导出| B[35D normal-only ONNX]
    C[自动 / Keyboard / Xbox] -->|速度、高度、状态| D[ROS 2 Controller + FSM]
    D -->|构造 obs float32 1×35| B
    B -->|actions float32 1×6| D
    D -->|腿位置 PD + 轮速度 PD| F[ros2_control]
    F --> H{后端选择}
    H -->|Sim2Sim| G[MuJoCo SystemInterface]
    H -->|Sim2Real| R[RealBridge<br/>单串口 + 普通 DT7]
    G -->|关节状态 + IMU| D
    R -->|相同语义的关节状态 + IMU| D
```

## 项目结构

```text
.
├── README.md                  # 项目入口与快速开始
├── DEPLOY.md                  # 环境、构建、运行和故障处理
├── PARAMETERS.md              # 唯一接口与参数说明
├── LICENSE
├── THIRD_PARTY_NOTICES.md
├── scripts/                   # bootstrap、build、demo、环境/手柄检查
└── src/
    ├── controllers/           # 35D 策略控制器和 ONNX 模型
    ├── interfaces/            # MuJoCo 与单串口 RealBridge 后端
    ├── middlewares/           # 一键 bringup 与控制器编排
    ├── resources/             # URDF/Xacro、MJCF、网格和资产许可
    └── tools/                 # Keyboard / Xbox 输入
```

使用文档仅保留本页、`DEPLOY.md` 和 `PARAMETERS.md`。`LICENSE`、第三方声明和模型/网格资产许可作为法律许可文件保留。

## 许可

源码许可见 [LICENSE](LICENSE)。ONNX 模型、MuJoCo、ONNX Runtime 与机器人网格的来源和许可见 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) 及对应资产目录中的许可文件。

## 引用 / Citation

如果本项目对你的研究有所帮助，请考虑引用：

If you find this project useful in your research, please consider citing:

```bibtex
@software{wheelbipe_ros2_sim2sim2026,
  author = {Zhang, Zhirui and Cui, Yu},
  title = {WheelBipe ROS 2 Sim2Sim / Sim2Real: Policy Deployment for Wheeled-legged Robots},
  url = {https://github.com/scutrobotlab/wheelbipe_ros2_sim2sim},
  year = {2026}
}
```

### Isolated Holepass-leg v2 deployment

The 2026-11-29 gas-slider CAD asset has a separate MuJoCo/XML, Xacro, 204-mesh directory, controller parameter set, and multiple checkpoint ONNX policies. It does not replace or modify the legacy `dogleg` deployment. Its model uses training-matched cylinder contacts for both drive wheels and all eight chassis rollers, convex mesh contacts elsewhere, and no robot self-collision.

```bash
cd /root/gpufree-data/wheeled-legged_RL/mujoco_3v3_deployment
source setup_ros_domain.bash
./scripts/start_holepassleg_v2_sim1000.sh
```

To test the 4000 checkpoint from the current `hpv2-height-landing-yaw01-from4500` run, use:

```bash
./scripts/start_holepassleg_v2_sim4000_hland.sh
```

To test the 5000 checkpoint and the high-tuck sequence, use:

```bash
./scripts/start_holepassleg_v2_sim5000_hightuck.sh
```

To open the 5000 checkpoint in the native MuJoCo viewer on the 3v3 STL map, with the robot spawned at the map center, use:

```bash
./scripts/start_holepassleg_v2_sim5000_classic_map.sh
```

This map viewer defaults to ROS domain 77 so it can run alongside a flat v2 viewer without sharing `/clock`. In a second terminal use the matching keyboard script:

```bash
./scripts/start_holepassleg_v2_classic_map_keyboard.sh
```

Press **J** to run the high-tuck sequence. Set `WHEELBIPE_CLASSIC_MAP_DOMAIN_ID` in both terminals to use another isolated domain.

In a second terminal, start keyboard input with the v2 namespace:

```bash
cd /root/gpufree-data/wheeled-legged_RL/mujoco_3v3_deployment
source setup_ros_domain.bash
./scripts/start_holepassleg_v2_landing_keyboard.sh
```

Press **I** to reset into a randomized airborne pose using the v2 training IK table. The sampler uses Isaac's airborne-reset ranges for root height, roll/pitch/yaw, root velocity, and 15–35 cm leg lengths with ±45° leg angles. It then re-enters normal RL mode and retains the keyboard's current velocity and height targets, without the fixed RECOVERY command override. Press **P** for the existing forward/backward fallen-pose recovery reset. Press **J** to immediately set the body-height target to 60 cm; when the upward-speed slope peaks, the target switches to 18 cm for tucking.

The v2 controller keeps raw bounded hip angles (no +/-180 degree wrap), matches its 0.5 rad/rad leg action scale and linear wheel-speed actions, and uses passive yaw damping instead of the Dogleg world-heading hold. The ros2_control hip-joint interface order matches the Isaac policy order: left-front, right-front, left-rear, right-rear. For a short non-graphical load check, append `--headless --duration 8`.
