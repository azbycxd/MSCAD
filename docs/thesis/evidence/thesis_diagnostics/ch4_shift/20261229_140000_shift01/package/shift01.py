"""CH4-SHIFT-01 评分参考实现。仅处理已对齐的分数，不读取数据集或标签。
数组 X 的形状为 (时间, 工段, 2)，末维依次为重构 R 和协同超额 D。
依赖 numpy>=1.22。代码仅用于本轮候选机制及指定对照。
"""
from dataclasses import dataclass
import numpy as np

BLOCK = 64
MODES = ("static", "free", "own", "catchup", "joint")


def _arr(x, ndim, name):
    a = np.asarray(x, dtype=np.float64)
    if a.ndim != ndim or not a.size or not np.isfinite(a).all() or np.any(a < 0):
        raise ValueError(f"{name} 须为非空、有限、非负的 {ndim} 维数组")
    return a


def _idx(x, n, name):
    a = np.asarray(x)
    if (a.ndim != 1 or a.dtype.kind not in "iu" or not len(a)
            or a.min() < 0 or a.max() >= n or len(np.unique(a)) != len(a)):
        raise ValueError(f"{name} 须为不重复的合法整数下标")
    return a


def mean_A(d_a):
    """只传入正常 A。若上轮已冻结精确均值，应直接读取并核对。"""
    return _arr(d_a, 2, "d_A").mean(axis=0, dtype=np.float64)


def stage_pair(r, d, mu, target, group):
    """完整 REC、同源原始绝对分歧、正常 A 列均值、目标在 REC 中的列号、每个 REC 列的工段。
    接口要求调用方已用列名和端点键校验顺序。工段按升序输出。
    """
    r = _arr(r, 2, "r")
    d = _arr(d, 2, "d")
    mu = _arr(mu, 1, "mu")
    t = _idx(target, r.shape[1], "target")
    g = np.asarray(group)
    if (g.shape != (r.shape[1],) or g.dtype.kind not in "iu" or len(r) != len(d)
            or d.shape[1] != len(t) or mu.shape != (len(t),)):
        raise ValueError("列映射或长度不一致")
    order = np.unique(g)
    out = np.zeros((len(r), len(order), 2), dtype=np.float64)
    for j, group_id in enumerate(order):
        ix = np.flatnonzero(g == group_id)
        jt = np.flatnonzero(g[t] == group_id)
        out[:, j, 0] = r[:, ix].mean(axis=1, dtype=np.float64)
        if len(jt):
            bonus = np.maximum(0., d[:, jt] - mu[None, jt])
            out[:, j, 1] = np.sum(bonus, axis=1, dtype=np.float64) / len(ix)
    return out


def starts_from_keys(file_id, row, seconds):
    """输入已按原顺序选好的一个子集，秒为同源整数时间轴。不得按事件标记切段。"""
    f, r, s = map(np.asarray, (file_id, row, seconds))
    if f.ndim != 1 or f.size == 0 or r.shape != f.shape or s.shape != f.shape:
        raise ValueError("端点键形状不符")
    if r.dtype.kind not in "iu" or s.dtype.kind not in "iu":
        raise ValueError("原始行号和秒时间轴须为整数")
    dr = np.diff(r.astype(np.int64))
    dt = np.diff(s.astype(np.int64))
    same = f[1:] == f[:-1]
    if np.any(same & ((dr <= 0) | (dt <= 0))):
        raise ValueError("同片段内时间或端点非递增，先核对原片段编号")
    return np.r_[True, (~same) | (dr != 1) | (dt != 1)]


def _parts(x, starts):
    x = _arr(x, 3, "X")
    s = np.asarray(starts)
    if (x.shape[2] != 2 or s.shape != (len(x),) or s.dtype.kind != "b" or not s[0]):
        raise ValueError("X 应为 (N,G,2)，starts 为布尔段首掩码且从真开始")
    ix = np.r_[np.flatnonzero(s), len(x)]
    return x, list(zip(ix[:-1], ix[1:]))


@dataclass(frozen=True)
class Background:
    center: np.ndarray
    limit: np.ndarray


@dataclass(frozen=True)
class Frozen:
    bg: Background
    mode: str
    ref: np.ndarray
    tau: float
    cuts: np.ndarray
    b_alarms: int
    b_equal: int
    b_count: int


def fit_background(xa, starts_a):
    """只用 A 内完整块，中位数差绝不跨段。"""
    xa, parts = _parts(xa, starts_a)
    med, dif = [], []
    for lo, hi in parts:
        n = (hi - lo) // BLOCK
        if not n:
            continue
        z = xa[lo:lo+n*BLOCK].reshape(n, BLOCK, xa.shape[1], 2)
        m = np.median(z, axis=1)
        med.append(m)
        if n > 1:
            dif.append(np.abs(np.diff(m, axis=0)))
    if not dif:
        raise ValueError("A 无段内相邻完整块，无法估计变化限额")
    center = np.median(np.concatenate(med), axis=0)
    limit = np.quantile(np.concatenate(dif), .99, axis=0, method="linear")
    return Background(center, limit)


def _check_bg(bg, shape):
    for a in (bg.center, bg.limit):
        if not isinstance(a, np.ndarray) or _arr(a, 2, "背景参数").shape != shape:
            raise ValueError("背景参数形状不符")


def _update(u, prev, h, q, mode):
    """u 是刚结束块的超额中位数。返回只在下一块生效的抵扣量和更新系数。
    q=0 的分量不扣背景，也不限制另一分量。除 static 外各行采用同一退化规则。
    """
    active = q > 0
    if mode == "static":
        return np.zeros_like(u), np.zeros_like(u)
    if mode == "free":
        return np.where(active, u, 0.), active.astype(float)
    if mode not in ("own", "catchup", "joint"):
        raise ValueError("不存在该对照")
    a = np.maximum(u - (h if mode == "catchup" else prev), 0.)
    ratio = np.ones_like(q)
    np.divide(q, a, out=ratio, where=active & (a > q))
    if mode != "own":
        ratio = np.broadcast_to(ratio.min(axis=1, keepdims=True), q.shape)
    # min(q, ...) 仅消除浮点末位超限。
    admit = np.minimum(q, ratio*a)
    return (np.where(active, np.minimum(u, h+admit), 0.),
            np.where(active, ratio, 0.))


def replay(x, starts, bg, mode, trace=False):
    """每一块先评分，再以完整块更新。片段末尾不足 64 个点仍逐点评分。
    trace=True 时返回 (J, log)，log 中保存块首索引、实际用过的背景和可核对的块末状态。
    """
    if mode not in MODES:
        raise ValueError("未定义的实验行")
    x, parts = _parts(x, starts)
    _check_bg(bg, x.shape[1:])
    j = np.empty(x.shape[:2], dtype=np.float64)
    log = []
    for lo, hi in parts:
        prev = np.zeros_like(bg.center)
        h = np.zeros_like(bg.center)
        for i in range(lo, hi, BLOCK):
            stop = min(i + BLOCK, hi)
            raw = x[i:stop]
            y = np.maximum(0., raw - h)
            j[i:stop] = y[:, :, 0] + y[:, :, 1]
            if stop - i != BLOCK:
                if trace:
                    log.append((int(i), int(stop), h.copy(), None, None, None))
                continue
            u = np.maximum(0., np.median(raw, axis=0) - bg.center)
            h_new, ratio = _update(u, prev, h, bg.limit, mode)
            if trace:
                log.append((int(i), int(stop), h.copy(), u.copy(), ratio.copy(), h_new.copy()))
            prev, h = u, h_new
    if not np.isfinite(j).all():
        raise ArithmeticError("工段分数非有限")
    return (j, log) if trace else j


def evidence(ref, j):
    """按工段用 A 左插入位置求上尾证据，再取最大值。"""
    ref = _arr(ref, 2, "ref")
    j = _arr(j, 2, "J")
    if ref.shape[1] != j.shape[1] or np.any(np.diff(ref, axis=0) < 0):
        raise ValueError("参考数组必须同列并升序")
    n = len(ref)
    score = np.zeros(len(j))
    for g in range(j.shape[1]):
        k = np.searchsorted(ref[:, g], j[:, g], side="left")
        score = np.maximum(score, -np.log10((1. + n - k)/(1. + n)))
    return score


def exact_limits(ref, tau):
    """报警等价的每工段原始 J 上界，仅用于报警，不替代排序分数。"""
    n = len(ref)
    values = -np.log10((1. + n - np.arange(n+1))/(1. + n))
    k = int(np.searchsorted(values, tau, side="right"))
    if k == n+1:
        return np.full(ref.shape[1], np.inf)
    if k == 0:
        return np.full(ref.shape[1], -np.inf)
    return ref[k-1].copy()


def freeze(xa, starts_a, xb, starts_b, mode, bg=None):
    """背景与参考值在 A 上建立，每个方法在 B 上独立固定判定界限。"""
    if bg is None:
        bg = fit_background(xa, starts_a)
    ja = replay(xa, starts_a, bg, mode)
    jb = replay(xb, starts_b, bg, mode)
    ref = np.sort(ja, axis=0)
    sb = evidence(ref, jb)
    tau = float(np.quantile(sb, .99, method="linear"))
    cuts = exact_limits(ref, tau)
    if not np.array_equal(sb > tau, np.any(jb > cuts, axis=1)):
        raise ArithmeticError("B 紧凑报警不等价")
    return Frozen(bg, mode, ref, tau, cuts, int(np.count_nonzero(sb > tau)),
                  int(np.count_nonzero(sb == tau)), len(sb))


def predict(xt, starts_t, frozen):
    j = replay(xt, starts_t, frozen.bg, frozen.mode)
    score = evidence(frozen.ref, j)
    alarm = score > frozen.tau
    if not np.array_equal(alarm, np.any(j > frozen.cuts, axis=1)):
        raise ArithmeticError("测试紧凑报警不等价")
    return score, alarm, j
