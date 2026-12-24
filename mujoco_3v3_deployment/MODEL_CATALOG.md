# ONNX 模型管理清单

更新日期：2026-12-24。范围为本部署目录，以下为本地文件核查结果。

## 默认策略与启动入口

- 默认文件：`src/controllers/template_ros2_controller/policy/parallel/holepassleg-v2-2500-mjump.onnx`。
- 来源：`model_2500_mjump.pt`，运动跳跃训练第 2500 轮，属于 Flat 运动跳跃策略；不是 Rough 训练产物。
- 输入／输出：`obs float32[1,35]` → `actions float32[1,6]`，部署执行策略均值。
- 唯一默认仿真脚本：`./scripts/start_holepassleg_v2_sim.sh`。
- 场景：Holepass v2、3v3 STL 地图、经典 MuJoCo 界面、自由视角。
- 键盘脚本：`./scripts/start_holepassleg_v2_classic_map_keyboard.sh`；两端默认 ROS domain 77。
- 未设置 `WHEELBIPE_RL_MODEL_PATH` 时加载上述策略；显式设置时加载指定文件。
- `demo.sh --holepassleg-v2` 和 v2 控制器参数的默认模型也指向此文件。

旧的 `start_*sim<轮次>*.sh` 检查点专用脚本已删除；模型本体及来源 JSON 保留。
`demo.sh` 是支持多机型的底层工具，键盘、构建和资产准备脚本继续保留。

## 数量与目录

源模型统一存放于 `src/controllers/template_ros2_controller/policy/parallel/`，共 **22 个**：
Holepass v2 11 个、Holepass v1 5 个、Dogleg 3 个、V14 1 个、Xiaochuan 2 个。
11 个 v2 模型均有同名 JSON，包含原始 PT 路径、轮次、PT/ONNX SHA-256 和导出核对记录。

`install/` 中的 ONNX 是构建产生的副本，不是独立版本，也不纳入上面的 22 个模型。
更新模型以 `src/` 为准；重新构建会安装默认 2500pt 模型及其 JSON。
Git 状态为本清单提交时的状态，**已跟踪不等于已推送**；后续以 `git status` 和远程分支为准。
2000-mjump、2500-mjump 及其 JSON 随本清单一并纳入版本管理；原始训练日志中的 PT 不随此清单分发。

## 全量模型清单

用途以训练系列、来源记录为依据，文件名中的轮次不能用于比较不同系列策略的优劣。
历史模型不是当前默认，不因保留文件而自动切换。

| ONNX 文件 | 系列 | 原始检查点 | 输入 → 输出 | 导出记录 | 用途 | Git 状态 |
|---|---|---|---|---|---|---|
| [V14-35-flat-and-rotation-13k.onnx](src/controllers/template_ros2_controller/policy/parallel/V14-35-flat-and-rotation-13k.onnx) | V14 | 未附精确 PT 记录 | 1×35 → 1×6 | 无 | 历史保留 | 已跟踪 |
| [dogleg-neutral-2000.onnx](src/controllers/template_ros2_controller/policy/parallel/dogleg-neutral-2000.onnx) | Dogleg | 未附精确 PT 记录 | 1×35 → 1×6 | 无 | 历史保留 | 已跟踪 |
| [dogleg-neutral-2500.onnx](src/controllers/template_ros2_controller/policy/parallel/dogleg-neutral-2500.onnx) | Dogleg | 未附精确 PT 记录 | 1×35 → 1×6 | 无 | 历史保留 | 已跟踪 |
| [dogleg-rough-1500.onnx](src/controllers/template_ros2_controller/policy/parallel/dogleg-rough-1500.onnx) | Dogleg | 未附精确 PT 记录 | 1×35 → 1×6 | 无 | 历史保留 | 已跟踪 |
| [holepass-v1-jump-3000.onnx](src/controllers/template_ros2_controller/policy/parallel/holepass-v1-jump-3000.onnx) | Holepass v1 | 未附精确 PT 记录 | 1×35 → 1×6 | 无 | 历史保留 | 已跟踪 |
| [holepass-v1-jump-4000.onnx](src/controllers/template_ros2_controller/policy/parallel/holepass-v1-jump-4000.onnx) | Holepass v1 | 未附精确 PT 记录 | 1×35 → 1×6 | 无 | 历史保留 | 已跟踪 |
| [holepass-v1-jump-hcurr-1000.onnx](src/controllers/template_ros2_controller/policy/parallel/holepass-v1-jump-hcurr-1000.onnx) | Holepass v1 | 未附精确 PT 记录 | 1×35 → 1×6 | 无 | 历史保留 | 已跟踪 |
| [holepass-v1-jump-hcurr-2000.onnx](src/controllers/template_ros2_controller/policy/parallel/holepass-v1-jump-hcurr-2000.onnx) | Holepass v1 | 未附精确 PT 记录 | 1×35 → 1×6 | 无 | 历史保留 | 已跟踪 |
| [holepass-v1-jump-hcurr-2999.onnx](src/controllers/template_ros2_controller/policy/parallel/holepass-v1-jump-hcurr-2999.onnx) | Holepass v1 | 未附精确 PT 记录 | 1×35 → 1×6 | 无 | 历史保留 | 已跟踪 |
| [holepassleg-v2-1000.onnx](src/controllers/template_ros2_controller/policy/parallel/holepassleg-v2-1000.onnx) | Holepass v2 | `model_1000_hpv2.pt` | 1×35 → 1×6 | [JSON](src/controllers/template_ros2_controller/policy/parallel/holepassleg-v2-1000.json) | 历史保留 | 已跟踪 |
| [holepassleg-v2-2000-mjump.onnx](src/controllers/template_ros2_controller/policy/parallel/holepassleg-v2-2000-mjump.onnx) | Holepass v2 | `model_2000_mjump.pt` | 1×35 → 1×6 | [JSON](src/controllers/template_ros2_controller/policy/parallel/holepassleg-v2-2000-mjump.json) | 历史保留 | 已跟踪 |
| [holepassleg-v2-2000-prog.onnx](src/controllers/template_ros2_controller/policy/parallel/holepassleg-v2-2000-prog.onnx) | Holepass v2 | `model_2000_prog.pt` | 1×35 → 1×6 | [JSON](src/controllers/template_ros2_controller/policy/parallel/holepassleg-v2-2000-prog.json) | 历史保留 | 已跟踪 |
| [holepassleg-v2-2500-mjump.onnx](src/controllers/template_ros2_controller/policy/parallel/holepassleg-v2-2500-mjump.onnx) | Holepass v2 | `model_2500_mjump.pt` | 1×35 → 1×6 | [JSON](src/controllers/template_ros2_controller/policy/parallel/holepassleg-v2-2500-mjump.json) | **默认** | 已跟踪 |
| [holepassleg-v2-3500-prog.onnx](src/controllers/template_ros2_controller/policy/parallel/holepassleg-v2-3500-prog.onnx) | Holepass v2 | `model_3500_prog.pt` | 1×35 → 1×6 | [JSON](src/controllers/template_ros2_controller/policy/parallel/holepassleg-v2-3500-prog.json) | 历史保留 | 已跟踪 |
| [holepassleg-v2-4000-hland.onnx](src/controllers/template_ros2_controller/policy/parallel/holepassleg-v2-4000-hland.onnx) | Holepass v2 | `model_4000_hland.pt` | 1×35 → 1×6 | [JSON](src/controllers/template_ros2_controller/policy/parallel/holepassleg-v2-4000-hland.json) | 历史保留 | 已跟踪 |
| [holepassleg-v2-4000-prog.onnx](src/controllers/template_ros2_controller/policy/parallel/holepassleg-v2-4000-prog.onnx) | Holepass v2 | `model_4000_prog.pt` | 1×35 → 1×6 | [JSON](src/controllers/template_ros2_controller/policy/parallel/holepassleg-v2-4000-prog.json) | 历史保留 | 已跟踪 |
| [holepassleg-v2-4500-hland-test.onnx](src/controllers/template_ros2_controller/policy/parallel/holepassleg-v2-4500-hland-test.onnx) | Holepass v2 | `model_4500_hland.pt` | 1×35 → 1×6 | [JSON](src/controllers/template_ros2_controller/policy/parallel/holepassleg-v2-4500-hland-test.json) | 历史保留 | 已跟踪 |
| [holepassleg-v2-4500-yaw01.onnx](src/controllers/template_ros2_controller/policy/parallel/holepassleg-v2-4500-yaw01.onnx) | Holepass v2 | `model_4500_yaw01.pt` | 1×35 → 1×6 | [JSON](src/controllers/template_ros2_controller/policy/parallel/holepassleg-v2-4500-yaw01.json) | 历史保留 | 已跟踪 |
| [holepassleg-v2-5000-hland.onnx](src/controllers/template_ros2_controller/policy/parallel/holepassleg-v2-5000-hland.onnx) | Holepass v2 | `model_5000_hland.pt` | 1×35 → 1×6 | [JSON](src/controllers/template_ros2_controller/policy/parallel/holepassleg-v2-5000-hland.json) | 历史保留 | 已跟踪 |
| [holepassleg-v2-5999-hland-test.onnx](src/controllers/template_ros2_controller/policy/parallel/holepassleg-v2-5999-hland-test.onnx) | Holepass v2 | `model_5999_hland.pt` | 1×35 → 1×6 | [JSON](src/controllers/template_ros2_controller/policy/parallel/holepassleg-v2-5999-hland-test.json) | 历史保留 | 已跟踪 |
| [xiaochuan-1000.onnx](src/controllers/template_ros2_controller/policy/parallel/xiaochuan-1000.onnx) | Xiaochuan | 未附精确 PT 记录 | 1×35 → 1×12 | 无 | 历史保留 | 已跟踪 |
| [xiaochuan-5999.onnx](src/controllers/template_ros2_controller/policy/parallel/xiaochuan-5999.onnx) | Xiaochuan | 未附精确 PT 记录 | 1×35 → 1×12 | 无 | 历史保留 | 已跟踪 |

## v2 精确训练来源

下列绝对路径取自导出 JSON，指向导出时服务器上的训练日志；日志本身不一定随 Git 分发。
JSON 内的 `onnx` 可能保留迁移前的绝对路径，实际部署文件位置以上表和当前启动脚本为准。
完整 PT/ONNX 校验值以同名 JSON 为准。

| ONNX | 原始 PT 绝对路径 |
|---|---|
| `holepassleg-v2-1000.onnx` | `/root/gpufree-data/wheeled-legged_RL/logs/rsl_rl/holepassleg_v2/2026-11-30_06-25_hpv2-250hz-16k-pre-rollerfix/model_1000_hpv2.pt` |
| `holepassleg-v2-2000-mjump.onnx` | `/root/gpufree-data/wheeled-legged_RL/logs/rsl_rl/holepassleg_v2/2026-12-10_15-24-12_jupyter-wue549eu-pjkbk2dn/model_2000_mjump.pt` |
| `holepassleg-v2-2000-prog.onnx` | `/root/gpufree-data/wheeled-legged_RL/logs/rsl_rl/holepassleg_v2/2026-12-02_11-01-55_hpv2-progressive-readyjump-5pct-16384/model_2000_prog.pt` |
| `holepassleg-v2-2500-mjump.onnx` | `/root/gpufree-data/wheeled-legged_RL/logs/rsl_rl/holepassleg_v2/2026-12-10_15-24-12_jupyter-wue549eu-pjkbk2dn/model_2500_mjump.pt` |
| `holepassleg-v2-3500-prog.onnx` | `/root/gpufree-data/wheeled-legged_RL/logs/rsl_rl/holepassleg_v2/2026-12-02_22-03-08_hpv2-progressive-readyjump-5pct-16384-resume2000/model_3500_prog.pt` |
| `holepassleg-v2-4000-hland.onnx` | `/root/gpufree-data/wheeled-legged_RL/logs/rsl_rl/holepassleg_v2/2026-12-01_09-13-55_hpv2-height-landing-yaw01-from4500-16384/model_4000_hland.pt` |
| `holepassleg-v2-4000-prog.onnx` | `/root/gpufree-data/wheeled-legged_RL/logs/rsl_rl/holepassleg_v2/2026-12-02_22-03-08_hpv2-progressive-readyjump-5pct-16384-resume2000/model_4000_prog.pt` |
| `holepassleg-v2-4500-hland-test.onnx` | `/root/gpufree-data/wheeled-legged_RL/logs/rsl_rl/holepassleg_v2/2026-12-01_09-13-55_hpv2-height-landing-yaw01-from4500-16384/model_4500_hland.pt` |
| `holepassleg-v2-4500-yaw01.onnx` | `/root/gpufree-data/wheeled-legged_RL/logs/rsl_rl/holepassleg_v2_yaw_compare/2026-12-01_02-13-01_yaw01_from4000/model_4500_yaw01.pt` |
| `holepassleg-v2-5000-hland.onnx` | `/root/gpufree-data/wheeled-legged_RL/logs/rsl_rl/holepassleg_v2/2026-12-01_09-13-55_hpv2-height-landing-yaw01-from4500-16384/model_5000_hland.pt` |
| `holepassleg-v2-5999-hland-test.onnx` | `/root/gpufree-data/wheeled-legged_RL/logs/rsl_rl/holepassleg_v2/2026-12-01_09-13-55_hpv2-height-landing-yaw01-from4500-16384/model_5999_hland.pt` |

系列含义：`yaw01` 为角速度平方误差对照；`hland` 为高度／落地预训练；
`prog` 为渐进跳跃预训练；`mjump` 为原地／低速运动跳跃。
`test` 标识历史测试导出，不表示优于正式默认策略。

其他 11 个历史模型没有同名 JSON，无法仅凭文件名恢复精确训练日志或 PT 来源，
清单将其标为“未附精确 PT 记录”，不填造来源。V14 发布来源另见
[策略资产许可](src/controllers/template_ros2_controller/policy/ASSET_LICENSE.md)
及 [第三方说明](THIRD_PARTY_NOTICES.md)。

## 文件校验

以下 SHA-256 针对本地 `src/` 内的 ONNX 本体。

| ONNX | SHA-256 |
|---|---|
| `V14-35-flat-and-rotation-13k.onnx` | `a1244761f7ede02f8c80d076d4315a25f014df43df3f7f0d20c2ca5bcd518719` |
| `dogleg-neutral-2000.onnx` | `a1cb5cb55e2e4d0add20f38c34128cda713d6deaa6d4bbe5c42baf5149e8f14c` |
| `dogleg-neutral-2500.onnx` | `88409a963d36588109998edf67f1d1cc23fc7969b7e9013bdee160d3ec22b39d` |
| `dogleg-rough-1500.onnx` | `3ecb6e75c3de78733ca4b2044071900d82b58d0fd3d0799601ec89302da1a098` |
| `holepass-v1-jump-3000.onnx` | `51c4ed46a9c5d9f291ef3ba708cabdfc9cd1175b4e857946e3d0ad27b1556d66` |
| `holepass-v1-jump-4000.onnx` | `3dc46335e3b2edf19a5891efe4d0f3bf3bb284057f190b5bcd6bec328006056c` |
| `holepass-v1-jump-hcurr-1000.onnx` | `c5a03ccf7157893066280db73823a5f069e65ddb406fc0e491e12b81ed6de03f` |
| `holepass-v1-jump-hcurr-2000.onnx` | `bdc0faa2e1ed28261c52739f197d3c480f279d7690ec13af64adf913c514c209` |
| `holepass-v1-jump-hcurr-2999.onnx` | `78d87bfbf1f3e16c5575f72b2933f659b47807326b6bd9723930b8a02924db4f` |
| `holepassleg-v2-1000.onnx` | `32147eddc00ab3077db321b3de3ef57dec1fb67d5542156e5f419c6fae323590` |
| `holepassleg-v2-2000-mjump.onnx` | `5c07b9bfef54db4060c524d0cf26e3e57143d6e159f4e336cd3c74a71a03ba2f` |
| `holepassleg-v2-2000-prog.onnx` | `eef49ed1b85598b6a1be9caca58c88997d938dd28f148dffc037af984d3ad06c` |
| `holepassleg-v2-2500-mjump.onnx` | `c136f044049758cd4a7e9d7525bff21ff1da56a7393cbd1cea78981db2b7b905` |
| `holepassleg-v2-3500-prog.onnx` | `1078990b2ba291e6e8d74a386651c142393e30bcd2f7a639365044d95344f3d2` |
| `holepassleg-v2-4000-hland.onnx` | `92c5e98aa8d3ccffe58b82f932c8c50c2d79b7a889fe18b3b444226821db2b83` |
| `holepassleg-v2-4000-prog.onnx` | `ac8b94c3ff675035982a15f1376f9cf1b81fa675b7adcdbac1b180a8603664ed` |
| `holepassleg-v2-4500-hland-test.onnx` | `9926f97285f435693141e8bd1c44543f7589f9c92d58376c4f33283ad0854390` |
| `holepassleg-v2-4500-yaw01.onnx` | `f93c6dfde1ace775bb4423b153d0bc1e416bb748e8d4cf44df3f6958d4d83c62` |
| `holepassleg-v2-5000-hland.onnx` | `4ebcaf1d718e3bcc2d4b446fd472f2a0ce0da9ddc83fe2ef7260b195e07396f8` |
| `holepassleg-v2-5999-hland-test.onnx` | `ee334cb85458f7c85d6fe2a7a0f8b8847e27a3030462a4854d11f481722503e9` |
| `xiaochuan-1000.onnx` | `bd320a7f3805b7d752955f43156e419fd1b904acebbb63802cb1cc65956ca368` |
| `xiaochuan-5999.onnx` | `3afdcbbc3e0f021ca6dfc1087a01d0aff7ac3af063eb2742b46ef7744604f811` |

## 维护方式

1. 新导出使用明确文件名 `<机器人>-<轮次>-<训练系列>.onnx`，同时保留同名 JSON；不得覆盖不同来源的同名模型。
2. 使用训练仓库的 `scripts/export_holepassleg_v2_onnx.py` 导出 v2 策略，记录准确 PT 来源并完成 CPU 输出核对。
3. 新增／删除模型时同步更新本清单的数量、来源和 SHA-256；文件尚未提交时明确记录。
4. 更换默认策略时，同步修改 `scripts/start_holepassleg_v2_sim.sh`、`scripts/demo.sh` 的 v2 默认值、v2 控制器参数、CMake 安装项，以及本清单和快速启动文档。不得另建检查点专用启动脚本。
5. 需要对比历史 v2 模型时使用同一入口，例如：

```bash
WHEELBIPE_RL_MODEL_PATH="$PWD/src/controllers/template_ros2_controller/policy/parallel/holepassleg-v2-2000-mjump.onnx" \
  ./scripts/start_holepassleg_v2_sim.sh
```

恢复默认：

```bash
unset WHEELBIPE_RL_MODEL_PATH
./scripts/start_holepassleg_v2_sim.sh
```

旧 V14、Dogleg、Holepass v1、Xiaochuan 模型应配合各自的机器人资产与参数，
不能仅因网络维度相同就直接套用 Holepass v2 默认入口。
