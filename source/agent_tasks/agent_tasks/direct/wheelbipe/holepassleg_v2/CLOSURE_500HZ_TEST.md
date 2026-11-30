# 500 Hz 物理 / 100 Hz 策略周期闭链复测

测试时仅修改验证脚本运行参数。测试完成后一度将 v2 生产配置同步为 500/100 Hz；目前按用户后续要求，生产策略已恢复为 50 Hz，物理仍为 500 Hz。下表是 200/50 Hz 与 500/100 Hz 的历史测试记录。
两次都使用单环境、同一资产、种子 20261130、相同随机化流程、12 次位置迭代和 6 次速度迭代、250 mm 工作姿态保持、5 秒物理时间。两次随机化后的总质量均为 19.936893463 kg。

| 指标 | 200 Hz 物理 / 50 Hz 策略 | 500 Hz 物理 / 100 Hz 策略 |
|---|---:|---:|
| 物理步长 | 0.005 s | 0.002 s |
| decimation | 4 | 5 |
| 全部连接、全部时刻最大误差 | 1.157730 mm | 0.306935 mm |
| 0.5 秒后最大误差 | 1.150840 mm | 0.195906 mm |
| 左小腿—连接杆闭链最终误差 | 0.998959 mm | 0.156707 mm |
| 右小腿—连接杆闭链最终误差 | 0.936065 mm | 0.149528 mm |

新峰值来自 `right_calf_coupler_closure_minus`，发生在 0.016 s。左右轮均持续检测到接地；各连接完整统计见资产目录 `verification_500hz_100hz.json`。

此保持测试在策略周期刷新恒定目标，PD 和气弹簧在每个物理步更新；另运行 30 次 env.step 校验 100 Hz 环境步长及 35 维观测/6 维动作。没有加载训练策略，也未测试跳跃等剧烈运动，不能将改进归因于策略推理频率，亦不代表部署性能。

每步计算全部 14 个闭链连接的两端局部锚点在世界坐标中的欧氏距离；接触传感器在本次频率覆盖测试中每个物理步更新。旧基准记录在 `verification.json`，不被覆盖。

```bash
cd /root/gpufree-data/wheeled-legged_RL
export TERM=xterm-256color
export PYTHONPATH="$PWD/source/agent_world:$PWD/source/agent_tasks:$PWD/source/agent_rl:$PWD"
/workspace/isaaclab/isaaclab.sh -p scripts/verify_holepassleg_v2.py \
  --headless --device cuda:0 --training-resets \
  --physics-hz 500 --policy-hz 100 --steps 2500 \
  --report source/agent_world/agent_world/assets/usd_files/holepassleg_v2/verification_500hz_100hz.json
```
