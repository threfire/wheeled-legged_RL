# STM32H7 推理测试

将 `policy.c` 和 `policy.h` 加入 STM32CubeIDE 工程，并确保链接数学库。接口 `policy_predict(observation, action)` 接收 35 个 `float` 策略观测，输出 6 个 `float` 动作。权重为 INT8，每层激活为 INT16，点积使用 INT32 累加，ELU 使用 `expf`。

## 量化策略到 chassis 的部署流程

部署固件每 1 ms 用最新策略动作和轮端速度运行一次 [轮速 PI](chassis/algorithm/wheel_pi.h)。目标为动作乘 10，限幅 ±150 rad/s。内部按轮端 rpm 计算，左负右正只在 CAN 接口处转换。左轮 Kp/Ki 为 0.16/2.40，右轮为 0.15/2.25，使用固定标称摩擦前馈。积分贡献限于 ±0.45 A，同向饱和冻结，零目标清积分，电流限于 ±20 A。零目标仍有速度制动，卸力才清状态并发送零电流。历史辨识的 WHEEL_ID_POLICY 保留原比例环。

策略部署按以下路径维护：

1. 在 `windows_mujoco_deployment/policy/` 维护供 Windows MuJoCo 使用的量化策略 `policy.c`、接口 `policy.h` 和 `quantization_report.json`。
2. 在 Windows MuJoCo 中编译并运行策略，使用量化报告和 `compare_policy_backends.py` 等测试检查输出及闭环行为。测试记录应注明模型来源、观测数据范围和量化方式。
3. 选定通过测试的实现后，将对应的 `policy.c` 和 `policy.h` 同步到 `c/policy.c`、`c/policy.h`。量化报告也应随版本留存，便于追溯。
4. 将 `c/policy.c`、`c/policy.h` 同步到 `c/chassis/algorithm/policy.c`、`c/chassis/algorithm/policy.h`，再通过 chassis 工程构建、板端 DWT 测速和 USB HIL 验证实际部署。

目前 `c/policy.c` 与 `c/chassis/algorithm/policy.c` 内容一致，头文件也一致，两者均由 `holepassleg-v2-2500-mjump.onnx` 量化生成，并采用固定 INT16 激活尺度。Windows MuJoCo 目录中的 C 策略也来自同一 ONNX，但采用逐样本动态激活缩放。因此模型权重来源相同，运行时量化方式仍有区别，各自的量化报告只对应各自实现。板端结果还需通过 chassis 工程构建、DWT 测速和 USB HIL 验证。

从仓库根目录重新生成时，可分别执行以下命令。静态模式输出到 `c/`，动态模式输出到 Windows MuJoCo 部署目录。

```powershell
python scripts/quantize_holepassleg_v2_to_c.py --activation-mode static --output-dir c
python scripts/quantize_holepassleg_v2_to_c.py --activation-mode dynamic --output-dir windows_mujoco_deployment/policy
```

输入按训练环境的顺序组织，并在调用前应用相同裁剪和缩放。顺序为 `command(3)`、`task_flag(0)`、`height_cmd(1)`、`root_ang_vel_b(3)`、`projected_gravity_b(3)`、`joint_pos(6)`、`joint_vel_leg(4)`、`joint_vel_wheel(2)`、`actions(6)`、`ctrl_mode_obs(7)`。其中观测缩放包括 `height_cmd ×5`、`root_ang_vel_b ×0.5`、腿与轮关节速度各乘 `0.1`，`ctrl_mode_obs` 第 6 项乘 `5`。`actions` 应传入上一控制周期的策略动作。

在初始化阶段启用 DWT 周期计数器：

```c
CoreDebug->DEMCR |= CoreDebug_DEMCR_TRCENA_Msk;
DWT->CYCCNT = 0U;
DWT->CTRL |= DWT_CTRL_CYCCNTENA_Msk;
```

在控制任务中先调用若干次预热，再测量同一组输入：

```c
uint32_t start = DWT->CYCCNT;
policy_predict(observation, action);
uint32_t cycles = DWT->CYCCNT - start;
float inference_us = (float)cycles * 1000000.0f / (float)SystemCoreClock;
```

记录多次调用的中位数、最大值和周期数。与原 Cube.AI 版本比较时，保持同一 H7 主频、编译优化、缓存设置和观测输入，计时范围都覆盖输入量化、网络推理与动作输出。当前仓库的 PC 基准只用于初筛，不能代替 H7 上的 DWT 实测。

## H7 实机推理测速记录

当时使用 Release 优化、保留 DWARF 的隔离测速固件。固件只执行 HAL 和系统时钟初始化、策略预热及 DWT 计时，然后停在调试循环，不初始化 GPIO、电机通信外设或 FreeRTOS，因此不会进入底盘控制链路。

测量对象为 `policy_predict()`，覆盖 35 维输入量化、三层全连接/ELU 和 6 维动作输出。使用 4 组静态合成观测交替测试，先预热 16 次，再采集 128 次。DWT 统计期间关闭中断。该结果不包含传感器读取和在线观测组装耗时。

STM32H723 上两轮结果相同，主频 550 MHz，策略推理均值 2,078,771 周期（3,779.58 μs），中位数 2,079,089.5 周期（3,780.16 μs），P95 2,083,205 周期（3,787.65 μs），最小值 2,073,701 周期（3,770.37 μs），最大值 2,083,206 周期（3,787.65 μs）。ChipView 中 `policy_bench_result.status == 2` 表示测量完成，结果结构体可直接读取。

复测时在 `c/chassis` 执行 `python firmware.py policy-bench`，使用 `build/policy-test/policy-bench.elf`。

## USB 硬件在环

`Balanced-infantry.ioc` 沿用达妙 `CtrBoard-H7_USB` 例程的 USB 配置。PA11 为 D−，PA12 为 D+。USB OTG HS 使用内置全速 PHY 和 HSI48 48 MHz 时钟，USB Device 类为 CDC。USB 中断优先级为 5，系统主频维持 550 MHz。

USB 的 HAL 配置、初始化、中断入口和 CDC 中间件由 CubeMX 生成。完整工程重新生成前，本机需要安装原项目引用的 `X-CUBE-ALGOBUILD 1.4.0`。本次使用 CubeMX 6.17 和工程原用的 STM32CubeH7 1.12.1，在临时工程生成后仅合入 USB 相关产物。保留原工程的 FreeRTOS、DSP 和底盘配置。

在 `c/chassis` 构建隔离固件。

```powershell
python firmware.py policy-usb
```

烧录 `build/policy-test/policy-usb.hex` 后，用数据线从控制板 USB 接口连接电脑。HIL 固件只运行 USB 和策略推理，跳过底盘、电机通信和 FreeRTOS 初始化。测速、HIL 与部署镜像分别命名并独立链接。Keil 工程包含同一套 USB 源码。需要用 Keil 构建 HIL 时，在目标的 C/C++ 编译宏中加入 `HOLEPASS_POLICY_USB`。

在仓库根目录使用装有 `pyserial` 的 Python 先跑 USB 往返测试。将 `COM24` 换成控制板生成的端口。

```powershell
python c/holepass_usb.py COM24 --samples 200
```

再用本机 Windows MuJoCo 启动器启用同一个端口。

```powershell
.\windows_mujoco_deployment\run_windows_mujoco.bat --usb-port COM24
```

MuJoCo 按 50 Hz 组装观测并等待同序号动作，物理仿真仍用 500 Hz。串口超时或校验失败会报告错误并结束运行。板上运行本仓库已测速的静态量化模型，与 Windows 默认本地 DLL 的动态量化实现有差异。比较输出时应使用与板端一致的 `c/policy.c`。

| 消息 | 帧格式，所有数值为小端 | 大小 |
| --- | --- | --- |
| 观测 | `OBS1` + `uint32` 序号 + 35 个 `float32` + `uint32` CRC | 152 B |
| 动作 | `ACT1` + 同一 `uint32` 序号 + 6 个 `float32` + `uint32` CRC | 36 B |

CRC 覆盖此前所有帧字节，算法与 Python `zlib.crc32` 相同。一问一答，收到响应后才能发下一帧。USB 往返测试输出平均值、P95、最大值和超过 20 ms 的周期数。此前的 3.78 ms 测速仅覆盖板端推理。

此前已验证 GCC 的三种固件和 Keil 的 HIL 构建。主机测试通过 USB 分包、错误帧后的重同步和 MuJoCo 动作反馈。尚未烧录 HIL 固件，未测量实机 USB 枚举和往返时序。
