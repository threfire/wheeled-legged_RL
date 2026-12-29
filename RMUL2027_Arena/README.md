# RMUL 2027 3V3 独立场地

把整个 `RMUL2027_Arena` 复制到其他项目的主 MJCF 旁边。地图包含场地模型、贴图、碰撞体和摩擦随机化逻辑，不依赖 `sim/`、固件、原始 STL、GLB 或 PDF。已在 MuJoCo 4.0.1 上验证。

## 引入场地

单独打开场地可用 `python -m mujoco.viewer --mjcf RMUL2027_Arena/scene.xml`。也可在机器人主 XML 的 `<mujoco>` 下引入，如下例所示。把示例中的滑块换成自己的机器人。

```xml
<mujoco model="demo">
  <include file="RMUL2027_Arena/scene.xml"/>
  <worldbody>
    <body name="slider" pos="1.2 -4 0.051">
      <freejoint/>
      <geom type="box" size=".10 .10 .05" mass="1"/>
    </body>
  </worldbody>
</mujoco>
```

主 XML 用 `mujoco.MjModel.from_xml_path(...)` 加载。若用字符串生成主 XML，include 使用指向 scene.xml 的绝对路径。场地不设置宿主的重力、步长、积分器、角度单位或机器人。文件名需保留，场地内的名称以 `rmul_` 开头。

- 世界坐标以红方左上内角为原点，米制，X 向右，Y 向上，Z 离地向上。内场 X 为 0 至 12，Y 为 −8 至 0。红方补给区建议初始平面位置 (0.6, −1.0)。根据机器人模型自行确定离地高度。
- `scene.xml` 引入网格、贴图、灯光与碰撞。组 0 的 `rmul_surface` 用于可视化和射线测距。组 3 是隐藏的实体碰撞代理。激光仿真只需包含组 0 和要探测的其他物体组。
- `collision.xml` 提供地面、2 mm 局部覆胶、四面墙、工作台、高地、挡条和金属跨板。底面 Z=0，局部覆胶表面 Z=0.002 m。墙、工作台和跨板采用简化凸体。碰撞体 `contype=2`，普通障碍 `conaffinity=1`，PVC 为 5。默认的机器人碰撞位 1 可直接使用。自定义碰撞掩码时须匹配。

## 启用随时间变化的地胶摩擦

把上面的示例保存为 `demo.xml`。从它所在的目录运行以下 Python 代码。已有项目只需把负责仿真步进和复位的模块中的 `import mujoco as mj` 换成第一行。无需在项目中配置摩擦、设置计时器或注册回调。

```python
from RMUL2027_Arena import runtime as mj

m = mj.MjModel.from_xml_path("demo.xml")
d = mj.MjData(m)
for _ in range(500):
    mj.mj_step(m, d)
mj.mj_resetData(m, d)
```

`runtime.py` 在接触计算前按仿真时间更新滑动摩擦，支持 `mj_step`（含 `nstep`）、`mj_step1` 配合 `mj_step2`、`mj_forward` 和复位。相同仿真时刻反复刷新不会重抽。可用 `mj.surface(m).zones` 查看当前分区系数，用 `mj.surface(m).ground.seed` 查看本轮种子。一份模型共享一张场地，独立并行的环境需分别创建模型。

**仅加载 XML** 时，原生查看器、直接调用原生 MuJoCo 步进的程序或其他引擎内部的步进循环只使用 `collision.xml` 的静态分区值（种子 2027）。XML 不执行 Python。需要动态效果时请让场地包接管步进。

## 地图内的摩擦设置

`scene.xml` 中的 `rmul_friction` 是动态仿真的默认配置。修改后重新加载模型即可生效。

```xml
<numeric name="rmul_friction" data="0.70 0.10 0.25 0.30 -1"/>
```

| 顺序 | 默认值 | 含义 |
| --- | --- | --- |
| 1 | 0.70 | 基础滑动摩擦系数 μ |
| 2 | 0.10 | 总随机半幅，须小于基础值。设为 0 时全场恒定 |
| 3 | 0.25 | 每次跳动间隔的仿真秒数，设为 0 只保留分区差异 |
| 4 | 0.30 | 时间扰动占总半幅的比例，范围 0 到 1 |
| 5 | −1 | 每次复位自动换种子。填 0 到 4294967295 的整数可重放同一段变化 |

默认每个区域保留 ±0.07 的固定偏差，每 0.25 秒叠加一次 ±0.03 的随机扰动。初始时间段两部分共用同一个随机数，以兼容原有静态分布。之后每段的时间扰动独立抽取。μ 始终在 0.60 到 0.80 之间，相邻两段的变化量最多为 0.06。以上均为仿真假设，尚未用实测数据标定。

12 个接触区域包括主地面、中央控制区，以及红蓝双方的补给区、隧道地面、高地、高地控制区和隧道边台。只更新这些区域的滑动摩擦，墙体、金属板和机器人参数保持原值。

地胶使用 `priority=1`、`condim=3`，优先于默认 priority=0 的轮胎。更高优先级、自定义接触 pair 或禁用接触可能改变结果。参见 [MuJoCo 接触参数规则](https://mujoco.readthedocs.io/en/stable/modeling.html#contact-parameters)。没有轮地接触的运动学模型不能依靠贴图或摩擦参数自动产生抓地力。

场地与图案来自所提供的《RoboMaster 2027 机甲大师高校联盟赛比赛规则手册》V1.0.0 第 3.2 节，纹理以图 3-1 为基础。跨板收边、立面纹理及未标注尺寸为近似值。
