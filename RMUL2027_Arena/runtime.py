"""带场地时钟的 MuJoCo 入口。只处理声明了 rmul_friction 的模型。"""
from math import ceil, floor, isfinite
from weakref import WeakKeyDictionary

import mujoco as _mj

from .friction import GroundFriction, PREFIX


def __getattr__(name):
    # 模型、数据、渲染、mj_step2 等直接使用 MuJoCo 原有接口。
    return getattr(_mj, name)


class Surface:
    """每份 MjModel 对应一张场地。只保存索引，不持有模型引用。"""

    def __init__(self, model, params):
        if len(params) != 5:
            raise ValueError("rmul_friction 需要基础值、半幅、周期、跳动占比和种子")
        base, spread, self.period, self.share, seed = map(float, params)
        if not isfinite(self.period) or self.period < 0 or not 0 <= self.share <= 1:
            raise ValueError("摩擦跳动周期须非负，占比须在 0 到 1 之间")
        if not seed.is_integer():
            raise ValueError("场地种子须为整数，-1 表示自动抽取")
        self.ids = {g.name: i for i in range(model.ngeom)
                    if (g := model.geom(i)).name.startswith(PREFIX)}
        if not self.ids:
            raise ValueError("场地缺少 rmul_pvc_ 地胶碰撞体")
        self.zones = {}
        self.configure(GroundFriction(base, spread, None if seed == -1 else int(seed)))

    def configure(self, settings):
        """调试时可单独覆盖基础值、幅度或种子。周期和跳动占比始终由地图控制。"""
        if isinstance(settings, dict):
            old = self.ground
            settings = GroundFriction(settings.get("base", old.base),
                                      settings.get("spread", old.spread),
                                      settings.get("seed", old.seed if old.pinned else None))
        self.ground = settings
        self.dynamic = bool(self.period and self.share and settings.spread)
        self.epoch = None

    def reset(self):
        if not self.ground.pinned:
            self.configure(GroundFriction(self.ground.base, self.ground.spread))
        self.epoch = None

    def sync(self, model, time):
        # 在碰撞检测前更新。补偿步长累加造成的分段边界浮点误差。
        epoch = floor(max(0., time) / self.period + 1e-9) if self.dynamic else 0
        if epoch == self.epoch:
            return
        self.zones = self.ground.sample(self.ids, epoch, self.share)
        for name, mu in self.zones.items():
            model.geom_friction[self.ids[name], 0] = mu
        self.epoch = epoch


# 摩擦存储在模型上。释放模型时自动释放状态，不安装全局回调。
_surfaces = WeakKeyDictionary()


def surface(m):
    if m not in _surfaces:
        i = _mj.mj_name2id(m, _mj.mjtObj.mjOBJ_NUMERIC, "rmul_friction")
        if i < 0:
            _surfaces[m] = None
        else:
            start = m.numeric_adr[i]
            _surfaces[m] = Surface(m, m.numeric_data[start:start + m.numeric_size[i]])
    return _surfaces[m]


def _sync(m, d, reset=False):
    field = surface(m)
    if field is not None:
        if reset:
            field.reset()
        field.sync(m, d.time)
    return field


def mj_step(m, d, nstep=1):
    field = _sync(m, d)
    if nstep <= 1 or field is None or not field.dynamic:
        return _mj.mj_step(m, d, nstep)
    # 批量推进只在跨段时拆分，保证与逐步推进用同一组接触参数。
    while nstep > 0:
        boundary = (field.epoch + 1 - 1e-9) * field.period
        count = min(nstep, max(1, ceil((boundary - d.time) / m.opt.timestep)))
        _mj.mj_step(m, d, count)
        nstep -= count
        if nstep:
            field.sync(m, d.time)


def mj_step1(m, d):
    _sync(m, d)
    _mj.mj_step1(m, d)


def mj_forward(m, d):
    _sync(m, d)
    _mj.mj_forward(m, d)


def mj_resetData(m, d):
    _mj.mj_resetData(m, d)
    _sync(m, d, reset=True)


def mj_resetDataKeyframe(m, d, key):
    _mj.mj_resetDataKeyframe(m, d, key)
    _sync(m, d, reset=True)


def mj_resetDataDebug(m, d, debug_value):
    _mj.mj_resetDataDebug(m, d, debug_value)
    _sync(m, d, reset=True)
