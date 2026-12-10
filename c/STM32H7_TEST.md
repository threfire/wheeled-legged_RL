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
