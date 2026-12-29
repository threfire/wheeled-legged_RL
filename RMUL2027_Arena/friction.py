"""地胶摩擦分布。导出静态场地与动态仿真共用同一组分区和种子规则。"""
from math import isfinite
from random import Random, SystemRandom

PREFIX = "rmul_pvc_"
BASE = 0.70
SPREAD = 0.10
XML_SEED = 2027


class GroundFriction:
    """显式种子可重放整轮变化。next() 切换到下一轮。"""

    def __init__(self, base=BASE, spread=SPREAD, seed=None):
        self.base = float(base)
        self.spread = float(spread)
        if not (isfinite(self.base) and isfinite(self.spread) and
                0 <= self.spread < self.base and isfinite(self.base + self.spread)):
            raise ValueError("摩擦要求基础值 > 0，随机幅度 ≥ 0 且小于基础值")
        self.pinned = seed is not None
        if not self.pinned:
            seed = SystemRandom().randrange(2**32)
        if not isinstance(seed, int) or not 0 <= seed < 2**32:
            raise ValueError("随机种子必须是 0 到 4294967295 之间的整数")
        self.seed = seed

    def next(self):
        return GroundFriction(self.base, self.spread, (self.seed + 1) % 2**32)

    def sample(self, names, epoch=0, share=0.0):
        """按时间段直接取样，重放和跳转时间都不依赖调用次数。第 0 段与静态导出一致。"""
        rng = Random(self.seed)
        jitter = Random((epoch << 32) | self.seed) if epoch and share else None
        values = {}
        for name in sorted(names):
            if not name.startswith(PREFIX):
                continue
            offset = rng.uniform(-self.spread, self.spread)
            if jitter is not None:
                offset = (1 - share) * offset + share * jitter.uniform(-self.spread, self.spread)
            values[name] = self.base + offset
        return values

    def apply(self, model):
        """只写入初始分布。连续仿真使用场地包的 runtime。"""
        values = self.sample(model.geom(i).name for i in range(model.ngeom))
        if not values:
            raise ValueError("没有找到 rmul_pvc_ 接触体，请确认已加载 RMUL2027_Arena")
        for name, mu in values.items():
            model.geom(name).friction[0] = mu
        return values
