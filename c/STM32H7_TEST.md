# STM32H7 推理测试

将 `policy.c` 和 `policy.h` 加入 STM32CubeIDE 工程，并确保链接数学库。接口 `policy_predict(observation, action)` 接收 35 个 `float` 策略观测，输出 6 个 `float` 动作。权重为 INT8，每层激活为 INT16，点积使用 INT32 累加，ELU 使用 `expf`。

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

本次使用 `cmake --preset gcc-bench` 构建 Release 优化、保留 DWARF 的隔离测速固件。固件只执行 HAL 和系统时钟初始化、策略预热及 DWT 计时，然后停在调试循环，不初始化 GPIO、电机通信外设或 FreeRTOS，因此不会进入底盘控制链路。

测量对象为 `policy_predict()`，覆盖 35 维输入量化、三层全连接/ELU 和 6 维动作输出。使用 4 组静态合成观测交替测试，先预热 16 次，再采集 128 次。DWT 统计期间关闭中断。该结果不包含传感器读取和在线观测组装耗时。

STM32H723 上两轮结果相同，主频 550 MHz，策略推理均值 2,078,771 周期（3,779.58 μs），中位数 2,079,089.5 周期（3,780.16 μs），P95 2,083,205 周期（3,787.65 μs），最小值 2,073,701 周期（3,770.37 μs），最大值 2,083,206 周期（3,787.65 μs）。ChipView 中 `policy_bench_result.status == 2` 表示测量完成，结果结构体可直接读取。

普通固件使用 `gcc` 预设，只有 `gcc-bench` 会启用停留测速模式。板上当前仍运行测速固件，避免重启进入未经现场验证的完整底盘应用。
