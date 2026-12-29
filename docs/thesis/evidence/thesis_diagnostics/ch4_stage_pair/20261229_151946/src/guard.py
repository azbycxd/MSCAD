"""CH4-GUARD-01. One frozen causal score and controls. No label API.
Every 16-point block is scored with the state after the previous complete block.
Time-major arrays. Python >=3.9, numpy >=1.22. No persistence or dataset access.
"""
from dataclasses import dataclass
import numpy as np

W = 16
ROWS = ("MAIN", "LIVE", "STAGE", "REC")
LOCKED = ("raw", "live", "main", "rec_route", "joint_route")


def matrix(x):
    x = np.asarray(x, dtype=np.float64)
    if x.ndim != 2 or not x.size or not np.all(np.isfinite(x)) or np.min(x) < 0:
        raise ValueError("finite nonnegative (time, channel) required")
    return x


def key_starts(seg, row, sec):
    seg, row, sec = map(np.asarray, (seg, row, sec))
    if (row.ndim != 1 or not len(row) or seg.shape != row.shape or sec.shape != row.shape
            or seg.dtype.kind not in "iuUS" or row.dtype.kind not in "iu" or sec.dtype.kind not in "iu"):
        raise ValueError("invalid segment or integer time keys")
    same = seg[1:] == seg[:-1]
    dr, ds = np.diff(row.astype(np.int64)), np.diff(sec.astype(np.int64))
    if np.any(same & ((dr <= 0) | (ds <= 0))):
        raise ValueError("non-increasing keys")
    return np.r_[True, (~same) | (dr != 1) | (ds != 1)]


def segments(starts, n):
    s = np.asarray(starts)
    if s.shape != (n,) or s.dtype.kind != 'b' or not s[0]:
        raise ValueError("invalid starts")
    ix = np.r_[np.flatnonzero(s), n]
    return list(zip(ix[:-1], ix[1:]))


def pack(r, d3, mu, target, group):
    """d3 is raw |self-cross| on frozen targets. target[j] is its REC column.
    The first C streams are REC, the remaining P are unscaled S3 excesses."""
    r, d = map(matrix, (r, d3))
    t, g = map(np.asarray, (target, group))
    mu = np.asarray(mu, dtype=np.float64)
    if (g.shape != (r.shape[1],) or g.dtype.kind not in 'iu' or t.ndim != 1
            or t.dtype.kind not in 'iu' or len(np.unique(t)) != len(t)
            or not len(t) or t.min() < 0 or t.max() >= len(g) or mu.shape != t.shape
            or not np.isfinite(mu).all() or (mu < 0).any() or d.shape != (len(r),len(t))):
        raise ValueError("invalid measurement mapping or normal mean")
    return np.column_stack((r, np.maximum(d-mu, 0.0)))


def aggregate(x, target, group):
    """Return [R_1,...,R_G,D_1,...,D_G], sorted by group id."""
    g, t = map(np.asarray, (group, target))
    if x.shape[1] != len(g)+len(t):
        raise ValueError("stream count differs from mapping")
    groups = np.unique(g)
    y = np.zeros((len(x),2*len(groups)), dtype=np.float64)
    for j, tag in enumerate(groups):
        idx = np.flatnonzero(g == tag)
        ii = np.flatnonzero(g[t] == tag)
        y[:,j] = x[:,idx].mean(axis=1, dtype=np.float64)
        if len(ii):
            y[:,j+len(groups)] = x[:,len(g)+ii].sum(axis=1, dtype=np.float64)/len(idx)
    return y


def levels(x):
    n = (len(x)//W)*W
    if n == 0:
        return np.empty((0,x.shape[1]))
    return np.median(x[:n].reshape(-1,W,x.shape[1]), axis=1)


def edges(m):
    """Five finished blocks. The middle block can straddle a step."""
    left = np.maximum(m[:-4],m[1:-3])
    right = np.minimum(m[3:-1],m[4:])
    gap = np.maximum(0., right-left-np.abs(m[1:-3]-m[:-4])-np.abs(m[4:]-m[3:-1]))
    return left, right, gap


@dataclass(frozen=True)
class Params:
    c: np.ndarray
    upper: np.ndarray
    edge: np.ndarray

    def check(self, n):
        if any(np.shape(z) != (n,) or np.any(~np.isfinite(z)) or np.min(z) < 0
               for z in (self.c, self.upper, self.edge)) or np.any(self.upper < self.c):
            raise ValueError("invalid params")


def affine_error(m):
    # For any affine trend l, D(m+l)=D(m). Positive gaps are bounded by |D|.
    # The absolute value is taken after the signed linear contrast.
    return np.abs((m[3:-1]-m[1:-3])-(m[1:-3]-m[:-4])-(m[4:]-m[3:-1]))


def estimate(a, starts):
    a = matrix(a)
    parts = [levels(a[i:j]) for i,j in segments(starts,len(a))]
    gs = [affine_error(m) for m in parts if len(m) >= 5]
    if not gs:
        raise ValueError("no five consecutive complete blocks in A")
    m = np.concatenate(parts)
    return Params(np.median(m,axis=0), np.quantile(m,.99,axis=0,method='linear'),
                  np.quantile(np.concatenate(gs),.99,axis=0,method='linear'))


def offset(v,p):
    # An unobservable upper envelope cannot justify any correction.
    return np.where((p.upper>0.) & (v>p.upper),v-p.c,0.)


def trace_blocks(m, p):
    """Arrays indexed by completed block. Nothing here may modify that block's score."""
    n, d = m.shape
    p.check(d)
    live, h, on = np.zeros_like(m), np.zeros_like(m), np.zeros_like(m,dtype=bool)
    if n >= 3:
        live[2:] = offset(np.minimum(np.minimum(m[2:],m[1:-1]),m[:-2]),p)
    h[:] = live
    if n < 5:
        return live, h, on
    left,right,gap = edges(m)
    candidate = (gap>p.edge) & (right>p.upper) & (p.upper>0.)
    low, high = offset(left,p), offset(right,p)
    ret = np.maximum(p.upper,left+p.edge)
    recent = np.maximum(m[3:-1],m[4:])
    # A stronger gap replaces (never adds to) a currently protected interval.
    # A return is processed before considering a new edge at the same block.
    # Vectorization across features only. Updates are sequential in time.
    strength = np.zeros(d)
    lo,hi,back = np.zeros(d),np.zeros(d),np.zeros(d)
    for j in range(len(recent)):
        strength[recent[j] <= back] = 0.
        change = candidate[j] & (gap[j] > strength)
        strength[change] = gap[j,change]
        lo[change] = low[j,change]
        hi[change] = high[j,change]
        back[change] = ret[j,change]
        active = strength > 0.
        on[j+4] = active
        v = live[j+4]
        h[j+4] = np.where(active,np.minimum(v,lo)+np.maximum(v-hi,0.),v)
    if np.any(h < 0) or np.any(h > live + 1e-11):
        raise AssertionError("invalid protected offset")
    return live,h,on


def replay(x, starts, p, protect=True, log=None):
    """Vectorized offline replay of a causal process. Can compare to Streaming.step."""
    x = matrix(x)
    y = x.copy()
    for lo,hi in segments(starts,len(x)):
        m = levels(x[lo:hi])
        live,h,on = trace_blocks(m,p)
        if log is not None:
            log.append((lo,hi,m,live,h,on))
        if hi-lo <= W:
            continue
        ob = h if protect else live
        n = (hi-lo)//W
        if n >= 2:
            y[lo+W:lo+n*W].reshape(n-1,W,-1)[:] -= ob[:n-1,None,:]
        if hi > lo+n*W:
            y[lo+n*W:hi] -= ob[n-1]
    np.maximum(y,0.,out=y)
    return y


class Streaming:
    """Independent point-at-a-time implementation for deployed correction and verification."""
    def __init__(self,p):
        self.p = p
        p.check(len(p.c))
        self.reset()

    def reset(self):
        self.window, self.m = [], []
        self.h = np.zeros_like(self.p.c,dtype=float)
        self.strength = np.zeros_like(self.h)
        self.lower,self.upper,self.back = [self.h.copy() for _ in range(3)]

    def step(self,x, starts=False):
        if starts:
            self.reset()
        v = np.asarray(x,dtype=float)
        if v.shape != self.h.shape or not np.isfinite(v).all() or np.any(v<0):
            raise ValueError("invalid stream point")
        out = np.maximum(0.,v-self.h)
        self.window.append(v.copy())
        if len(self.window)<W:
            return out
        self.m = self.m[-4:] + [np.median(np.stack(self.window),axis=0)]
        self.window.clear()
        if len(self.m) >= 3:
            self.h = offset(np.min(self.m[-3:],axis=0),self.p)
        if len(self.m)==5:
            a,b,_,d,e = self.m
            l,r = np.maximum(a,b),np.minimum(d,e)
            gap = np.maximum(0.,r-l-np.abs(a-b)-np.abs(d-e))
            self.strength[np.maximum(d,e) <= self.back] = 0
            up = (self.p.upper>0) & (r>self.p.upper) & (gap>self.p.edge) & (gap>self.strength)
            self.strength[up] = gap[up]
            active = self.strength>0
            self.lower[up] = offset(l,self.p)[up]
            self.upper[up] = offset(r,self.p)[up]
            self.back[up] = np.maximum(self.p.upper, l+self.p.edge)[up]
            adj = np.minimum(self.h,self.lower)+np.maximum(self.h-self.upper,0.)
            self.h[active] = adj[active]
        return out


def routes(stage, rec_only=False):
    r,d = np.split(stage,2,axis=1)
    return r.copy() if rec_only else np.hstack((r,r+d))


def assess(ref, y):
    """A one-sided empirical upper tail per column. One maximum per endpoint."""
    n = len(ref)
    if n==0 or y.shape[1] != ref.shape[1] or np.any(ref[1:]<ref[:-1]):
        raise ValueError("inconsistent references")
    s = np.zeros(len(y))
    for j in range(y.shape[1]):
        rank = np.searchsorted(ref[:,j], y[:,j], side='left')
        s = np.maximum(s,-np.log10((1.+n-rank)/(1.+n)))
    return s


def calibrate(a,b):
    a,b = matrix(a),matrix(b)
    ref = np.sort(a,axis=0)
    sb = assess(ref,b)
    tau = np.quantile(sb,.99,method="linear")
    n = len(ref)
    all_ev = -np.log10((1.+n-np.arange(n+1))/(1.+n))
    first = int(np.searchsorted(all_ev,tau,side='right'))
    if not first:
        raise ValueError("negative threshold")
    cuts = ref[first-1].copy() if first<=n else np.full(ref.shape[1],np.inf)
    if not np.array_equal(sb>tau,np.any(b>cuts,axis=1)):
        raise AssertionError("B raw boundary mismatch")
    return dict(ref=ref,tau=tau,cuts=cuts,b_gt=np.sum(sb>tau),b_eq=np.sum(sb==tau),
                n_b=len(b),saturated=(first>n))


def compute(x, starts, t, g, p, stage_p, logs=None):
    """MAIN + 3 ablations. No changes to predictor, mu or stage assignments."""
    out = {}
    y0=aggregate(x,t,g)
    out["RAW"]=routes(y0)
    out["STAGE"]=routes(replay(y0,starts,stage_p))
    del y0
    for name,flag in [('LIVE',False),('MAIN',True)]:
        corrected=replay(x,starts,p,flag,logs if flag else None)
        y=aggregate(corrected,t,g)
        out[name]=routes(y)
        if flag:
            out["REC"]=routes(y,True)
        del corrected
    if not (np.all(out['LIVE']<=out['MAIN']+1e-10) and np.all(out['MAIN']<=out['RAW']+1e-10)):
        raise AssertionError("route nesting")
    return out


def decisions(y, state):
    rows={}
    for name in ROWS:
        f = state[name]
        score = assess(f['ref'],y[name])
        flag = score>f['tau']
        if not np.array_equal(flag,np.any(y[name]>f['cuts'],axis=1)):
            raise AssertionError("compact flag mismatch")
        rows[name] = dict(score=score, flag=flag)
    cuts=state["MAIN"]["cuts"]
    def hit(z,cut):
        return np.any(z>cut,axis=1)
    r,j=np.split(y["MAIN"],2,axis=1)
    cr,cj=np.split(cuts,2)
    locked = dict(raw=hit(y["RAW"],cuts),live=hit(y["LIVE"],cuts),main=hit(y["MAIN"],cuts),
                  rec_route=hit(r,cr),joint_route=hit(j,cj))
    if (np.any(locked["live"] & ~locked["main"]) or np.any(locked["main"] & ~locked["raw"])
        or not np.array_equal(locked["main"],locked["rec_route"]|locked["joint_route"])):
        raise AssertionError("locked flags inconsistent")
    return rows,locked
