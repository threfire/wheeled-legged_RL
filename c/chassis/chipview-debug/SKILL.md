---
name: chipview-debug
description: 通过 ChipView MCP 读取 STM32 内存变量、结构体、采样数据和调试状态，并按用户指令控制 CPU 或烧录固件。用于 ST-Link、DAPLink 连接的本机调试。
---

使用已配置的 chipview MCP 工具。服务由 `ChipView.exe --mcp` 启动，自动打开界面并共享同一个探针会话，所有硬件操作在后台线程依次执行。

## 本项目固件实验工作流

对本项目的固件修改、烧录和实机实验，按用户明确要求优先使用项目构建产物与 pyOCD 直接执行，不经过 ChipView。只有用户明确要求使用 ChipView 时，才调用本 skill 后续的 ChipView 流程。

- 先在 `c/chassis` 运行 `python firmware.py <镜像名>`。Profile 12 只用 `sysid-hip`，匹配 `build/sysid/sysid-hip.elf` 与同名 BIN。轮端选 `sysid-wheel`，4000 点无激励采集选 `sysid-passive`，测速和 HIL 分别选 `policy-bench`、`policy-usb`，常规底盘选 `deploy`。不使用历史输出目录。
- 用户要求烧录时追加 `--flash`，脚本使用 normal 模式、扇区擦除及读回校验。烧录与启动实验分开。采集用匹配 ELF 解析符号，勿复制旧地址。
- 详见 `algorithm/HIP_SYSID_PROTOCOL.md`。当前主动版未将 stop_request、心跳或 interlock_ok 用作停机保障，不能依赖断开 pyOCD 或软件停止来撤力。
- pyOCD 目标为 `stm32h723xx`，探针 UID 为 `ff694ad7`。SWD 连接默认使用 10 MHz，命令行传 `-f 10000000`，烧录、读回和采集脚本统一引用 `firmware.py` 的 `SWD_HZ`。烧录默认禁止 full erase。
- 辨识采集统一用 `c/chassis/sysid_stream.py` 的 Reader，在启动前建文件。LOG1 为 256 帧环形区，按匹配 ELF 定位 sysid_stream、sysid_frames。禁用历史固定地址、整轮回读脚本。仅在 JSON 的 complete=true 且终态正常时认定本轮成功。
- profile 12 的固件增益请求字段经过固件比例换算。请求 `kp=48000`、`kd=125` 时，实际增益为 `120 N·m/rad`、`2.5 N·m·s/rad`。每次测试应在固件日志中核对 `active_kp`、`active_kd`，不能只看请求值。
- 实验配置、启动、日志读取和保存直接通过 pyOCD 执行。实验原始数据写入项目 `work/`，不要覆盖既有采样。
- 烧录后先核实固件运行状态和测试终态，再分析响应。不得把编译成功写成实机验证成功。

先用 `status` 查看连接；需要连接时用 `list_probes` 取得 uid，用 `open_project` 识别目标和 AXF/ELF，再调用 `connect`。多个探针时明确选择 uid；更换设备前调用 `disconnect`。

`list_variables` 按名称检索，`describe_variable` 查看结构体成员与地址，`read_variables` 支持 `g_state.member`、`g_array[0].value`，展开上限为 1024 个标量。首次读取会核对符号文件与设备 Flash 内容；使用与板上固件同次编译的 AXF/ELF。

`read_memory` 在 CPU 保持当前状态时读取原始字节；外设寄存器可能具有读后清除行为。多个运行中变量的读取可能跨越应用更新时刻。

`snapshot` 暂停CPU捕获当前观测列表，然后恢复原运行状态并返回捕获值。它会停止连续采样；DMA等总线主设备及数据缓存仍受硬件配置影响。`write_variable` 默认在CPU运行中修改RAM标量并读回校验。传入`allow_running=false`时先要求CPU暂停；工具会检查地址位于RAM并读回校验。CPU同时运行时程序可能更新该变量，位域仍要求CPU已暂停。`call_stack` 使用DWARF调用帧信息返回已解析函数层级，缺失规则时提供停止原因；`threads` 读取FreeRTOS任务列表，两者都要求CPU已暂停及符号与设备匹配。

`capture` 采集 0.05～10 秒并返回实测频率、统计量与样本，可用 csv_path 导出全部数据。该调用期间界面操作排队，界面连续采样须先停止。返回请求频率和实测频率，分析时使用样本 time_s 时间戳。

按用户已授权的调试范围执行暂停、单步、复位、设置断点、写入或烧录。`read_registers`、硬件断点、`write_memory` 要求 CPU 已暂停；运行状态下先明确执行 `control(action="halt")`，操作结束按调试意图恢复运行。RAM 写入最多 4096 字节并读回校验。

`flash_firmware` 支持 BIN、HEX、AXF/ELF，复用界面的范围验证和读回校验，完成后复位运行。full_erase 默认 false；G4 默认保留菜单参数区。full_erase 为 true 时清除全片 Flash 含参数。调用超时后先查询状态，核实结果后再决定下一步。
