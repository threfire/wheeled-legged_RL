# H723 髋部辨识协议

在 `c/chassis` 执行 `python firmware.py sysid-hip`。仅构建，烧录需显式追加 `--flash`。读取符号时使用同一镜像的 ELF。无激励的 4000 点采集单独使用 `python firmware.py sysid-passive`。

| 镜像 | 标识 | 状态区 | 单帧 | 上限 | 支持模式 |
|---|---|---:|---:|---:|---|
| sysid-hip | HIP3，0x33504948，版本 3 | 512 B | 64 B | 3000 | 6、10、11、12 |
| sysid-passive | HIP1，0x31504948，版本 1 | 320 B | 48 B | 4000 | 0、1 |

两者均为小端、1 kHz、model_id=2。轮端和髋部使用互斥固件。板端 LOG1 环形区只保留最新 256 帧，PC 必须在启动前就绪。状态区版本和原始帧布局不变，旧版整轮读取工具不兼容。见 [PC 采集说明](../../../README.md#log1)。

## 运行限制

**普通辨识模式不会通过 stop_request 停机。** 除下述前摆核验外，主动版未用 arm、proof、heartbeat、interlock_ok 作为完整的启动或停机条件。速度与关节行程选项只参与配置检查。实验前必须有独立断电手段，固定机身并留足机构运动空间。禁止把断开调试器作为停机方式。

第 14 项单侧前摆核验仅在 Profile 12 且 `proof=0x46574431` 时选用。启动需 `arm=start_request`、非零心跳、互锁满足、四轴失能且静止。实测起角减去请求行程须落在 −45° ± 0.005 rad，腿长增量为零，单程至少 1250 ms，退坡至少 80 ms。逆解目标最高 397 mm。实测反馈保留原下限，另检查意外压缩超过起始目标 8 mm，未增设固定的反馈上限。

该核验在运行中检查停止请求、心跳超过 100 ms 未变化、互锁丢失、非目标轴使能、目标侧关节速度超过 2.5 rad/s、反馈力矩超过 10 N·m、前摆超过 0.88 rad 或向后超出起点 0.06 rad。触发后停止输出并进入失能确认。第 14 项使用 6 N·m/轴指令限幅，1.3 s 前摆、260 ms 保持、1.3 s 回程，结束时退坡失能。

HIP3 启动前和运行时只对受测腿检查以下实测值，单轴模式也检查同腿两个髋。任一轴反馈力矩绝对值 > 40 N·m 置位 7，腿长 < 115 mm 置位 14，摆角相对机身正下方的绝对值 > π/2 置位 15。边界值允许，实测腿长无上限（max_leg_length=0）。另一腿仍须满足原有的反馈有效性检查。Profile 12 的逆解目标范围仍为 115～397 mm，每轴指令限幅最多 ±35 N·m。limits[25:27] 发布 1571 mrad 和 40000 mN·m 作为配置上界，运行阈值固定，摆角按 π/2 精确比较。

启动拒绝位见 reject。运行中触发时当拍清零指令并请求失能，锁存 fault_code，确认失能后结束 LOG1。日志保留至故障前一拍，PC 仍需读完已发布的帧并保存终态。故障轮不得作为完整实验。

主动版会检查反馈新鲜度、使能状态、调度时序和 CAN 发送情况。结束时检查 fault_code、phase、enabled_mask、四轴状态和采样完整性。仅凭 status 或 ready 无法判定实验成功。

## 坐标与请求

Profile 12 支持定目标腿长纯摆。step_mrad 为腿长行程（0～300 mm），positive_ms 为相对起点的摆幅（0～1000 mrad），两者不能同时为零。摆幅超过 900 mrad 时半程至少 1300 ms。seed 为 1 向后，0 向前。启动时同时检查目标腿长和目标绝对摆角，整个往返共用同一半余弦进度。

按电机本体选轴。CAN 01 左后 LR、02 左前 LF、03 右后 RR、04 右前 RF，反馈依次为 0x51～0x54。leg_select 0 左、1 右，joint_select 0 后、1 前。每侧后电机对应模型 front1 (φ4)，前电机对应 rear1 (φ1)。旧版 CSV 若标记 lf 对应 0x51，则按反馈 ID 重新关联，同侧 LF/LR、RF/RR 对调，原始 BIN 顺序不变。

坐标系 X 前、Y 左、Z 上。腿摆角前负后正，x = −L sin(θ)，z = −L cos(θ)。方向及编码器零偏从本轮状态读取。

读取 `hip_sysid` 时核对前后 snapshot_seq 一致且为偶数。只按字段写入请求，最后写新的非零 start_request。核对 start_ack、run_id、reject（HIP3）、log_valid 和实际生效参数。不要自动重发。sample_count 为累计记录数。流式读取以 sysid_stream.published 为准，使用 sysid_frames[index % 256]。断连后先核验同一轮次，禁止拼接不同轮次。

## HIP3 主动辨识

capabilities 为 0x1FFF。模式是否允许还要检查 limits[21] 与 begin_run 的模式范围。该位图当前为 0x9C40，最低 13 位只启用 6、10、11、12。即使源码保留其他实验函数，也不能据此判断可以启动。

|偏移|类型|字段和约定|
|---|---|---|
|0、4、8|3×u32|start_request、stop_request、duration_ms|
|12～15|4×u8|profile、leg_select、joint_select、kd，Kd 单位 0.01 Nm·s/rad|
|16、20、24|3×u32|arm、heartbeat、proof|
|28、30|2×u16|amplitude 单位 mNm，kp 单位 mNm/rad|
|32～319|同 v1|状态码和故障位沿用 v1。176 为本拍量化前的机身系请求，288 为锁存幅值 Nm，292～312 为基础筛查值，主动模式额外限制见下文|
|320|u32|reject，最近处理的新启动请求拒绝位图，拒绝时保留旧日志|
|324|4×u32|probe，LR、LF、RR、RF 各轴最近正常完成并失能的方向测试 run_id，重启清零|
|340|4×f32|origin，启动时机身系四关节角 rad|
|356、360、364|3×f32|active_kp、active_kd、step_rad，SI 单位|
|368、372|2×u32|phase 为 0 空闲或被动、1 等待使能、2 已使能、3 等待失能。enabled_mask 低四位对应四轴|
|376、380|2×u32|active_proof、heartbeat_age，保留字段|
|384|32×u16|limits，配置边界与模式位图|
|448|16×u16|active_options，本轮锁存参数|
|480|16×u16|options，主机写入的请求选项|

options 依次为 pre_ms、post_ms、reverse、gap_ms、positive_ms、half_ms、seed、step_mrad、hold_ms、start_hz、end_hz、speed_mrad_s、travel_mrad、swing_mrad、feedback_mnm、start_speed。单位和特殊含义以 `hip_sysid.c` 的 valid_wave、begin_run 及对应模式为准。

- 6 为单轴扫频，10 为单轴扫描，11 为同腿双轴扫描。10、11 的实验背景见 [辨识计划](HIP3_FORMAL_IDENTIFICATION_PLAN.md)，历史参数需按当前配置复核。
- 12 为腿空间半余弦轨迹，经闭链逆解得到同腿双轴目标。joint_select=2。step_mrad 表示行程 mm，reverse=1 表示压缩，positive_ms 表示腿角行程 mrad，seed=1 表示腿角增加。端点腿长检查范围为 115～397 mm。
- 12 的 Kp = kp × 0.001 × 2.5，Kd = kd × 0.01 × 2。请求 48000、125 对应 120、2.5。PD 使用零目标速度，τ = Kp × wrap(qd − q) − Kd × dq。气弹簧前馈关闭，保留实体气弹簧。经过退坡后按幅值限幅，上限 35 N·m/轴。
- 中速对照使用右腿、3000 ms、前置 40 ms、收尾 80 ms、单程 850 ms、压缩 279 mm、保持 200 ms。目标端点还取决于每轮实测起点。

### HIP3 日志扩展

PC 上每条完整记录 64 字节。Python 格式 `<II6sHH6sHH6sHH6sHH4Hf4B`。前 48 字节与 v1 完全一致，反馈先于本拍发送。

|偏移|类型|意义|
|---|---|---|
|48|4×u16|code，四轴实际准备提交的 MIT 编码。0xFFFC 使能、0xFFFD 失能，特殊帧力矩留空。普通码 0～4095 按 direction×(code×108/4095−54) Nm 解码，零目标用 2047，有半步偏差|
|56|f32|target，Profile 12 在 DRIVE 阶段表示目标腿长 m，使能等待阶段不能按腿长解释。其余闭环模式为关节角 rad|
|60、61|2×u8|queued 为本拍入队位图，confirmed 为上一拍 TXBTO 位图。按轴低四位，未入队不能视作已发送。硬件发送完成不证明驱动器执行|
|62、63|2×u8|phase、axis，被动 axis=255|

导出保留原始 BIN、上述字段、四轴校正反馈、解码指令、两腿运动学和 JSON 锁存参数。用下一行 confirmed 对齐当前行，首行确认属于日志外，末行无下一行时标为未知。停止和故障撤力发生在采样区间之外时查终态。不得用快照填充高速指令，不得将使能帧解为力矩。拟合时使用真实时间戳、帧龄和发送有效性，分别保留输入与电机估计力矩。单轴局部测试不代表全行程动力学。

## HIP1 纯被动采集

此镜像不包含主动髋激励。只写请求区 0～14 字节，profile=0 或 1，时长 1～4000 ms。HIP3 与 HIP1 共用下表中的反馈字段，版本、大小、容量和请求扩展以各自布局为准。

## HipSysId 字段

偏移以字节计。仅偏移 0～14 可按字段写入，禁止整块回写。其他字段及保留区禁止上位机修改。

|偏移|类型|字段|定义|
|---:|---|---|---|
|0|uint32_t|`start_request`|启动令牌，0 表示无请求|
|4|uint32_t|`stop_request`|停止令牌，0 表示无请求|
|8|uint32_t|`duration_ms`|采集时长，1～4000 ms|
|12|uint8_t|`profile`|0 被动采集，1 运动学验证|
|13|uint8_t|`leg_select`|0 左，1 右，2 双腿，仅显示筛选|
|14|uint8_t|`joint_select`|0 后，1 前，2 双关节，仅显示筛选|
|15|uint8_t|`reserved0[17]`|保留，禁止写入|
|32|uint32_t|`snapshot_seq`|发布序号，奇数更新中，偶数稳定|
|36|uint32_t|`magic`|固定为 0x31504948，小端字节 HIP1|
|40|uint32_t|`version`|固定为 1|
|44|uint32_t|`capabilities`|位 0 被动，位 1 运动学，位 2 高速日志，位 3 实时反馈|
|48|uint16_t|`state_size`|固定为 320 字节|
|50|uint16_t|`record_size`|固定为 48 字节|
|52|uint32_t|`capacity`|固定为 4000 条|
|56|uint32_t|`sample_period_us`|标称周期 1000 us|
|60|uint32_t|`run_id`|最近接受的启动令牌|
|64|uint32_t|`start_ack`|最近处理的启动令牌，包括拒绝|
|68|uint32_t|`stop_ack`|最近处理的停止令牌|
|72|uint32_t|`sample_count`|本轮已完整发布的日志条数|
|76|uint32_t|`elapsed_ms`|本轮实际经过时间 ms|
|80|uint32_t|`dropped_samples`|未记录的控制采样点数|
|84|uint32_t|`missed_ticks`|错过的调度节拍数|
|88|uint32_t|`fault_code`|故障锁存位图|
|92|uint32_t|`active_duration_ms`|接受启动时锁存的时长|
|96|uint8_t|`compiled_enabled`|编译启用标志|
|97|uint8_t|`ready`|当前可启动标志|
|98|uint8_t|`status`|实验状态码|
|99|uint8_t|`log_valid`|本轮日志有效，早期帧可能已被覆盖|
|100|uint8_t|`active_profile`|本轮模式|
|101|uint8_t|`active_leg`|本轮腿选择|
|102|uint8_t|`active_joint`|本轮关节选择|
|103|uint8_t|`valid_mask`|低四位对应四路有效反馈|
|104|float|`zero_offset[4]`|原始编码器零偏 rad|
|120|int8_t|`direction[4]`|各轴方向，只允许 +1 或 -1|
|124|uint8_t|`motor_status[4]`|电机状态，0 失能、1 使能均允许被动采集，其余无效|
|128|float|`raw_angle[4]`|未校正的电机角 rad|
|144|float|`joint_angle[4]`|机身系髋角 rad|
|160|float|`joint_velocity[4]`|机身系髋角速度 rad/s|
|176|float|`torque_cmd[4]`|机身系力矩目标 Nm，第一版恒零|
|192|float|`torque_feedback[4]`|机身系电机反馈力矩 Nm|
|208|uint32_t|`feedback_age_us[4]`|最近一帧反馈年龄 us|
|224|uint32_t|`feedback_seq[4]`|各电机累计接收帧序号|
|240|float|`leg_length[2]`|腿长 m|
|248|float|`leg_angle[2]`|绕机身 +Y 的摆角 rad|
|256|float|`leg_velocity[2]`|腿长速度 m/s|
|264|float|`leg_angular_velocity[2]`|摆角速度 rad/s|
|272|float|`wheel_x[2]`|轮轴相对髋轴前向坐标 m|
|280|float|`wheel_z[2]`|轮轴相对髋轴向上坐标 m|
|288|float|`max_torque`|指令力矩绝对上限 Nm，第一版为零|
|292|float|`max_joint_velocity`|角速度绝对上限 rad/s|
|296|float|`min_leg_length`|采集腿长下界 m|
|300|float|`max_leg_length`|采集腿长上界 m|
|304|float|`min_leg_angle`|采集摆角下界 rad|
|308|float|`max_leg_angle`|采集摆角上界 rad|
|312|uint32_t|`stale_us`|反馈过期阈值 us|
|316|uint32_t|`model_id`|几何版本，Holepassleg-v2 当前几何为 2|

## 状态与故障

|status|含义|status|含义|
|---:|---|---:|---|
|0|空闲|8|互锁|
|1|运行|9|调度异常|
|2|正常完成|10|反馈过期|
|3|人工停止|11|日志异常|
|4|电机或其他故障|12|CAN 发送异常|
|5|配置无效|13|关节角越界|
|6|超速|14|腿长越界|
|7|力矩超限|15|腿摆角越界|

表中为枚举定义。应逐位检查 fault_code，枚举存在不代表对应保护已实现。

## 高速记录

本地 BIN 的第 i 条记录偏移为 record_size × i。以下描述两版共有的前 48 字节。Python 可用 `struct.Struct("<II" + "6sHH"*4)`。

|字节偏移|类型|含义|
|---:|---|---|
|0|uint32|sample_index，首点 0，漏节拍时跳号|
|4|uint32|timestamp_us，首点 0，以实际采样时刻计|
|8、18、28、38|各 10 字节|依次 LR、LF、RR、RF|

每个电机块的前 6 字节为原 CAN data[0..5]，后面依次为小端 uint16 age_us 和 uint16 seq。每路帧数据、序号及时间取自同一次接收，避免跨帧混读。序号按 65536 回绕，重复表示沿用上一帧，不等于板载丢点。age_us 超过 65534 或未知记 65535，超过 stale_us 或状态异常时该路无效。

```python
import math
def decode_motor(data, zero, direction):
    b0, b1, b2, b3, b4, b5 = data
    p = (b1 << 8) | b2
    v = (b3 << 4) | (b4 >> 4)
    t = ((b4 & 15) << 8) | b5
    raw = p * 6.28318 / 65535 - 3.14159
    q = direction * math.remainder(raw - zero, 2 * math.pi)
    dq = direction * (v * 90 / 4095 - 45)
    torque = direction * (t * 108 / 4095 - 54)
    return b0 >> 4, raw, q, dq, torque
```

以上采用当前 CAN_receive.h 的 ±3.14159 rad、±45 rad/s、±54 Nm。范围或编码改变必须升级协议。浮点对拍允许单精度舍入。跨 ±π 比较用角差归一化。原始反馈力矩为电机估计值。

## 导出与验收

- 保存原始日志字节、CSV 和元数据 JSON。CSV 含 sample_index、timestamp_us、time_s，每个 lr/lf/rr/rf 的 raw_angle、angle、velocity、torque_cmd、torque_feedback、status、age_us、seq，以及 left/right 的 leg_length、leg_angle。无效值留空，保留原始字节。v1 的 torque_cmd 由零目标约束推得，不是总线实测值。腿部量按同目录 leg_position.c 重建，避免用低频快照填充高速记录。
- JSON 保存协议版本、固件标识、时间、run_id、锁存配置、方向和零偏、model_id、结束状态、故障、实际采样间隔统计、丢点数、重复帧统计、各列单位和来源。检查时间及索引递增、容量、缺口和字节数，不插值补点。
