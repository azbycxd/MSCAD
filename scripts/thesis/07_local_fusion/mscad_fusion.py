# -*- coding: utf-8 -*-
"""MSCAD 逐测点融合原型，仅使用现有缓存。Python >= 3.9，NumPy >= 1.22，scikit-learn。
在项目根目录运行 python -B mscad_fusion.py，或指定 --root 项目路径。
仅运行内置样例 python -B mscad_fusion.py --demo
执行后查看 outputs/thesis_diagnostics/ch4_local_fusion/ 最新时间目录。
结果文件 metrics.csv 给出所有行，changes.csv 为主方案减对照，events.csv 为逐事件明细。
stage_REC 只使用工段重构。S2_conditional 用观测与跨变量预测残差。
S3_conditional 使用未分方向的预测差。direction_constant 仅减去正常方向分量均值。
direction_conditional 是主方案。old_REC_S2 和 old_REC_S3 复现此前的全局融合。
所有新行共用工段聚合、A 校准和 B 的阈值规则。新方法只用 A 估计附加统计量，
不重新拟合原岭回归或卷积网络，不修改历史文件。工段误差项始终保留。
紧凑输出 deploy.npz 仅适用于同样预处理、模型、列序和固定报警工作点，不能用于计算 AP。
完整缓存集成测试另执行 python -B check_cache_io.py，需约 2 GB 临时磁盘。
"""
from __future__ import annotations
import argparse
import csv
import hashlib
import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np

TAG = 'RETROSPECTIVE_DIAGNOSTIC'
MAIN = 'direction_conditional'
METHODS = ('stage_REC', 'S2_conditional', 'S3_conditional',
           'direction_constant', MAIN)
BLOCK = 8192


def require(ok, description):
    if not ok:
        raise ValueError(str(description))


def directions(x, a, c):
    """x=当前观测，a=自历史预测，c=跨变量预测。沿 c 到 a 的方向分解分歧。
    H + C = |a-c|。H 在观测与自身历史预测一致时最大，C 在与跨变量预测一致时最大。
    """
    d = np.abs(a - c)
    h = np.clip((x - c) * np.sign(a - c), 0.0, d)
    return h, d - h


def components(z, a, c):
    h, k = directions(z, a, c)
    return {'S2': np.abs(z-c), 'S3': np.abs(a-c), 'H': h, 'C': k}


def normal_line(r, y):
    """逐目标计算正常 A 上的线性投影。斜率限制为非负，截距自由，常量列退化为均值。"""
    mx, my = r.mean(axis=0, dtype=np.float64), y.mean(axis=0, dtype=np.float64)
    dx = r - mx
    xx = np.sum(dx*dx, axis=0)
    xy = np.sum(dx*(y-my), axis=0)
    b = np.divide(np.maximum(xy, 0.), xx, out=np.zeros_like(xx),
                  where=(xx > 0) & (np.ptp(r, axis=0) > 0))
    require(np.isfinite(b).all(), '正常期斜率非有限')
    return np.stack((mx, my, b))


def expected(line, r, constant=False):
    mx, my, b = line
    if constant:
        return my
    return np.maximum(0., my + (r-mx)*b)


def excess(line, r, value, constant=False):
    return np.maximum(0., value - expected(line, r, constant))


def bonus(values, lines, r, method):
    if method in ('S2_conditional', 'S3_conditional'):
        key = method[:2]
        return excess(lines[key], r, values[key])
    require(method in (MAIN, 'direction_constant'), method)
    return (excess(lines['H'], r, values['H'], method == 'direction_constant')
            + excess(lines['C'], r, values['C'], method == 'direction_constant'))


def group_index(g):
    return [np.flatnonzero(g == i) for i in np.unique(g)]


def stage_means(r, groups):
    return np.column_stack([r[:, j].mean(axis=1, dtype=np.float64) for j in groups])


def evidence(sorted_a, x):
    """与 CH4-REF-01 相同的左侧查找及加一校正。"""
    return -np.log10((1. + len(sorted_a) - np.searchsorted(sorted_a, x, side='left')) /
                     (1. + len(sorted_a)))


def score(ref, m):
    return np.maximum.reduce([evidence(ref[:, j], m[:, j]) for j in range(m.shape[1])])


def exact_limits(ref, tau):
    """部署判定只需每个工段一个原始分数界值。保留并列与严格大于。
    对升序参考 a，若 k 是首个 E(k)>tau 的插入位置，则 left(x)>=k 等价于 x>a[k-1]。
    """
    n = len(ref)
    ev = -np.log10((1.+n-np.arange(n+1))/(1.+n))
    k = int(np.searchsorted(ev, tau, side='right'))
    if k == n+1:
        return np.full(ref.shape[1], np.inf)
    if k == 0:
        return np.full(ref.shape[1], -np.inf)
    return ref[k-1].copy()


def check_data(r, pred, target, g):
    require(r.ndim == 2 and g.shape == (r.shape[1],) and r.shape[0] > 0, 'REC 维度')
    require(len(np.unique(target)) == len(target) > 0 and target.min() >= 0
            and target.max() < r.shape[1], '目标列重复或越界')
    require(np.isfinite(r).all() and np.min(r) >= 0, 'REC 必须为有限的绝对误差')
    require(len(pred) == 3 and all(p.shape == (len(r), len(target)) and np.isfinite(p).all()
                                  for p in pred), '观测值及两组预测须逐点对齐且有限')


def stage_inputs(r, pred, target, g, lines, ids=METHODS):
    """每个目标上先加超额，再在工段内平均。无可靠预测的通道仍保留原重构项。"""
    check_data(r, pred, target, g)
    ix = group_index(g)
    groups = [(np.flatnonzero(g[target] == i), len(j)) for i, j in zip(np.unique(g), ix)]
    out = {m: np.empty((len(r), len(groups)), np.float64) for m in ids}
    for start in range(0, len(r), BLOCK):
        sl = slice(start, start + BLOCK)
        rb = np.asarray(r[sl], dtype=np.float64)
        base = stage_means(rb, ix)
        rt = rb[:, target]
        values = components(*(p[sl] for p in pred))
        for m in ids:
            out[m][sl] = base
            if m != 'stage_REC':
                b = bonus(values, lines, rt, m)
                for j, (col, n) in enumerate(groups):
                    if len(col):
                        out[m][sl, j] += np.sum(b[:, col], axis=1) / n
    require(all(np.isfinite(x).all() for x in out.values()), '融合中出现非有限数')
    return out


def fit(r, pred, target, g, ia, ib):
    """只接收正常验证数据。A 计算方向与工段参考，B 为每种方法单独定阈。"""
    check_data(r, pred, target, g)
    require(len(ia) > 0 and len(ib) > 0 and
            np.array_equal(np.sort(np.r_[ia, ib]), np.arange(len(r))), '正常 A/B 非互斥完备划分')
    rt = np.asarray(r[np.ix_(ia, target)], dtype=np.float64)
    parts = components(*(p[ia] for p in pred))
    lines = {k: normal_line(rt, y) for k, y in parts.items()}
    del parts, rt
    stages = stage_inputs(r, pred, target, g, lines)
    state = {}
    for name, matrix in stages.items():
        ref = np.sort(matrix[ia], axis=0)
        sb = score(ref, matrix[ib])
        tau = float(np.quantile(sb, 0.99, method='linear'))
        lim = exact_limits(ref, tau)
        require(np.array_equal(sb > tau, np.any(matrix[ib] > lim, axis=1)), 'B 紧凑报警不一致')
        state[name] = (ref, tau, lim, float(np.mean(sb > tau)))
    return lines, state


def compact_alarm(r, x, a, c, target, g, lines, limits):
    """无需正常参考数组的直接报警接口。r 形状 N×所有通道，其他三个矩阵 N×冻结目标。
    调用 np.load('deploy.npz') 可恢复 target, groups, H, C, limits。
    """
    m = stage_inputs(r, (x, a, c), target, g, lines, (MAIN,))[MAIN]
    return np.any(m > limits, axis=1)


def demo():
    # 训练样例含不同误差水平；让 H 或 C 在正常时随 r 成比例。待测两点 r、d 相同。
    r = np.arange(5, dtype=float)[:, None]
    a = np.full_like(r, 100.)
    c = a + 25.*r
    t = np.array([0])
    g = np.array([1])
    x0 = np.array([[100.], [150.]])
    p0 = (x0, np.full_like(x0, 100.), np.full_like(x0, 150.))
    r0 = np.full_like(x0, 2.)
    require(np.array_equal(np.abs(p0[1]-p0[2]), np.full_like(x0, 50.)), '样例')
    print('受控示例，非 HAI21 或 SWaT 结果。两个输入的重构误差均为 2，双预测分歧均为 50。')
    for i, xn in enumerate((a, c)):
        lines, state = fit(np.vstack([r, r]), tuple(np.vstack([p, p]) for p in (xn, a, c)),
                           t, g, np.arange(5), np.arange(5, 10))
        m = stage_inputs(r0, p0, t, g, lines)
        y = m[MAIN][:, 0]
        require(np.array_equal(y, ([2., 52.] if i == 0 else [52., 2.])), '方向判别')
        require(m['S3_conditional'][0, 0] == m['S3_conditional'][1, 0], '对照')
        print(('正常观测跟随自身历史' if i == 0 else '正常观测跟随跨变量预测'),
              '时，x=100、150 的校准前分数依次为', y.tolist())
    print('受控示例通过。')


def js(p):
    return json.loads(p.read_text(encoding='utf-8-sig'))


def write_json(p, data):
    with p.open('x', encoding='utf-8') as f:
        json.dump(data, f, ensure_ascii=False, indent=2, allow_nan=False)


def csv_write(p, rows):
    with p.open('x', encoding='utf-8-sig', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def sha(p):
    h = hashlib.sha256()
    with p.open('rb') as f:
        for chunk in iter(lambda: f.read(8*1024*1024), b''):
            h.update(chunk)
    return h.hexdigest()


def verify(p, expected):
    require(sha(p) == expected, '与既有清单哈希不一致 ' + str(p))


def names(values):
    return [str(x) for x in np.asarray(values).astype(str).tolist()]


def equal(a, b, what):
    require(np.array_equal(a, b), what)


def near(a, b, what, tol=1e-9):
    require(np.shape(a) == np.shape(b) and np.allclose(a, b, atol=tol, rtol=0.), what)


def idx_lookup(cols, targets):
    require(len(set(cols)) == len(cols) and len(set(targets)) == len(targets), '列名重复')
    return np.asarray([cols.index(i) for i in targets], dtype=int)


def old_branch(pred, params, k):
    z, a, c = pred
    out = np.zeros(len(z), dtype=float)
    par = np.asarray(params['S'+str(k)], dtype=float)
    require(par.shape == (z.shape[1], 2) and np.all(par[:, 1] > 0), '旧参数不完整')
    for j, (mu, sig) in enumerate(par):
        raw = np.abs((z if k == 2 else a)[:, j] - c[:, j])
        np.maximum(out, (raw-mu)/sig, out=out)
    return out


def frozen_normal(F, Q, K, out):
    f = js(F/'normal_freeze.json')['datasets']['hai']
    q = js(Q/'normal_freeze.json')
    k = js(K/'normal_freeze.json')['datasets']['hai']
    cols = f['map']['columns']
    targets = f['map']['targets']
    require(cols == k['normal_columns'] and targets == k['targets'] == q['target_order'],
            '各轮列名或冻结目标顺序不同')
    require(len(cols) == 79 and len(targets) == 54, '应为 79 列，54 个冻结目标')
    t = idx_lookup(cols, targets)
    g = np.asarray(f.get('groups', {}).get('R_real', f['map'].get('groups')), dtype=int)
    equal(np.unique(g), np.arange(1, 5), 'HAI 工段映射')
    require(g.shape == (len(cols),), '工段数与输入列不匹配')
    p = F/'cache/hai_normal.npz'
    verify(p, f['file_hash'])
    require(k['sha256'] == f['file_hash'], 'FEAS 与 REF 正常期来源不同')
    with np.load(p, allow_pickle=False) as n:
        r, key, time, ia, ib, ref0 = (n[x] for x in ('r','key','time','a','b','ref_R_real'))
    require((len(ia), len(ib), r.shape) == (92067, 92067, (184134, 79)), '正常区间偏差')
    pred = tuple(np.empty((len(r), len(t)), float) for _ in range(3))
    offset = 0
    is_a = []
    for j, seg in enumerate(q['segments']):
        name = 'normal/train%d_validation_predictions.npz' % (j+1)
        verify(Q/name, q['predictions'][name]['sha256'])
        with np.load(Q/name, allow_pickle=False) as n:
            require(names(n['target_order']) == targets and str(n['source_file'].item()) == seg['file'],
                    'P0-R 目标或文件不一致')
            take = n['valid'].astype(bool)
            raw = n['raw_index'][take]
            equal(raw, np.arange(seg['validation_start']+63, seg['end_exclusive']), '正常窗口端点')
            s = slice(offset, offset + len(raw))
            equal(np.column_stack((n['file_code'][take], raw)), key[s], '正常键未对齐')
            equal(n['timestamp'][take], time[s], '正常时间未对齐')
            equal(n['is_A'][take], np.arange(len(raw)) < len(raw)//2, 'A 半段')
            equal(n['is_B'][take], ~n['is_A'][take], 'B 半段')
            is_a.append(n['is_A'][take])
            for dst, src in zip(pred, ('z','pred_self','pred_cross')):
                dst[s] = n[src][take]
            offset += len(raw)
    require(offset == len(r), '未覆盖全部正常窗口')
    equal(np.flatnonzero(np.concatenate(is_a)), ia, 'A 与 FEAS 不一致')
    equal(np.flatnonzero(~np.concatenate(is_a)), ib, 'B 与 FEAS 不一致')
    verify(Q/'hai_normal_only.npz', q['normal_sha256'])
    with np.load(Q/'hai_normal_only.npz', allow_pickle=False) as old:
        equal(old['keys_63'], key, 'P0-R 同源键')
        for number in (2,3):
            normal_d = old_branch(pred, q['normal_parameters'], number)
            for tag, ix in [('A',ia), ('B',ib)]:
                near(normal_d[ix], old['D%d_%s' % (number, tag)], 'P0-R 正常 S%d %s' % (number, tag))
    lines, state = fit(r, pred, t, g, ia, ib)
    near(state['stage_REC'][0], ref0, '正常工段分数与 FEAS 不同', 1e-12)
    near(state['stage_REC'][1], k['FEAS_E1']['R_real']['value'], '正常工段阈值不同', 1e-12)
    np.savez(out/'normal.npz', **lines, **{'ref_'+m: v[0] for m,v in state.items()})
    np.savez(out/'deploy.npz', target=t, groups=g, H=lines['H'], C=lines['C'],
             limits=state[MAIN][2], columns=np.array(cols), targets=np.array(targets))
    write_json(out/'normal_freeze.json', dict(
        A=len(ia), B=len(ib), normal_sha=f['file_hash'], p0r_sha=q['normal_sha256'],
        thresholds={m:dict(q99=x[1], B_alarm_rate=x[3]) for m,x in state.items()},
        normal_file=sha(out/'normal.npz'), deploy_file=sha(out/'deploy.npz')))
    return t, g, lines, state, q


def test_scores(F, Q, K, V, out, frozen):
    t, g, lines, state, q = frozen
    b = js(F/'receipts/hai_binding.json')
    verify(F/'cache/hai_verified.npz', b['cache'])
    maskfile = K/'cache/hai_masks.npz'
    khash = {key.replace(chr(92), '/'):val for key,val in js(K/'normal_freeze.json')['artifacts'].items()}
    verify(maskfile, khash['cache/hai_masks.npz'])
    with np.load(F/'cache/hai_verified.npz', allow_pickle=False) as n, np.load(maskfile, allow_pickle=False) as m:
        keys = {k:n[k] for k in ('file','idx','time')}
        for key in keys:
            equal(keys[key], m[key], '测试键不同 '+key)
        mask = m['PURGED64'].astype(bool)
        r, R, D = n['r'], n['R'], n['D']
    require(mask.shape == (401690,) and mask.sum() == 358488 and r.shape == (401690,79),
            'PURGED64 掩码或 REC 维度不符')
    vp = V/'shared_predictions_hai.npz'
    receipt = js(V/'shared_source_hai.json')
    verify(vp, receipt['prediction_archive_sha256'])
    with np.load(vp, allow_pickle=False) as n:
        require(names(n['primary_target_order']) == q['target_order'], 'v6 与 P0-R 目标不同')
        j = idx_lookup(names(n['target_order']), q['target_order'])
        equal(n['local_index'], keys['idx'], '测试序号')
        equal(n['timestamp'], keys['time'], '测试时钟')
        equal(n['file_id'], np.array(['']+['test%d.csv.gz'%i for i in range(1,6)])[keys['file'].astype(int)],
              '测试文件名')
        require(n['valid_endpoint'].all(), '存在无效测试端点')
        pred = tuple(np.asarray(n[k][:, j], dtype=np.float64) for k in ('z','pred_self','pred_cross'))
        equal(n['S3_formal'], D, 'FEAS 和 v6 的 S3 分数不同')
        archived = n['S3_formal_raw']
        for l in range(0, len(mask), BLOCK):
            sl = slice(l, l+BLOCK)
            near(np.abs(pred[1][sl]-pred[2][sl]), archived[sl], '逐目标分歧校验', 1e-6)
        del archived
    near(old_branch(pred, q['normal_parameters'], 3), D, '旧 S3 聚合复核', 1e-6)
    d2 = old_branch(pred, q['normal_parameters'], 2)
    # 这里没有时间平滑、差分或滚动状态。先切 PURGED64 再构造逐点新分数。
    m = stage_inputs(r[mask], tuple(x[mask] for x in pred), t, g, lines)
    scores = {method:score(state[method][0], v) for method, v in m.items()}
    thresholds = {method:state[method][1] for method in m}
    for method, v in m.items():
        equal(scores[method] > thresholds[method], np.any(v > state[method][2], axis=1),
              '紧凑报警与完整分数不一致 '+method)
    with np.load(out/'deploy.npz', allow_pickle=False) as z:
        params = {k:z[k] for k in ('H','C','target','groups','limits')}
    idx = np.flatnonzero(mask)
    for l in range(0, len(idx), BLOCK):
        ix = idx[l:l+BLOCK]
        flags = compact_alarm(r[ix], *(u[ix] for u in pred), params['target'], params['groups'],
                              params, params['limits'])
        equal(flags, scores[MAIN][l:l+BLOCK] > thresholds[MAIN], '部署版报警不等价')
    # 旧融合只作对照，沿用原全局平均、v6 标准化及 P0-R 阈值。
    with np.load(Q/'hai_normal_only.npz', allow_pickle=False) as old:
        er = evidence(old['ECDF_R'], R[mask])
        for number, branch in [(2,d2), (3,D)]:
            method = 'old_REC_S%d'%number
            scores[method] = np.maximum(er, evidence(old['ECDF_%d'%number], branch[mask]))
            thresholds[method] = float(q['tau_%d'%number])
    require(all(np.isfinite(a).all() for a in scores.values()), '非有限分数')
    np.savez(out/'scores.npz', endpoint=idx, **scores)
    write_json(out/'thresholds.json', thresholds)
    return mask, keys, scores, thresholds, b['events']


def event_rows(method, flag, keep, keys, events):
    rows = []
    for e in events:
        l,h = int(e['start']), int(e['end'])
        s = slice(l,h)
        time = keys['time']
        require(0 <= l < h <= len(keep) and keys['file'][l] == keys['file'][h-1]
                and time[l] == e['onset'] and time[h-1] == e['offset']
                and np.all(np.diff(time[s]) == 1) and keep[s].all(), '事件区间 '+str(e['id']))
        seen = np.flatnonzero(flag[s])
        rows.append(dict(method=method, event_id=str(e['id']), high19=bool(e['high']),
                         endpoints=h-l, alarms=len(seen), coverage=len(seen)/(h-l),
                         hit=bool(10*len(seen) >= h-l), delay_s=int(seen[0]) if len(seen) else None))
    return rows


def metric_row(method, s, t, y, ev):
    from sklearn.metrics import average_precision_score, roc_auc_score
    alarm = s > t
    tp = int((y & alarm).sum())
    fp = int((~y & alarm).sum())
    return dict(method=method, n=len(y), threshold=t, TP=tp, FP=fp, AP=float(average_precision_score(y,s)),
                AUROC=float(roc_auc_score(y,s)), recall=tp/int(y.sum()), FPR=fp/int((~y).sum()),
                precision=tp/(tp+fp) if tp+fp else 0., F1=2*tp/(int(y.sum())+tp+fp),
                hits=sum(r['hit'] for r in ev), high19_hits=sum(r['hit'] and r['high19'] for r in ev),
                avg_coverage=float(np.mean([r['coverage'] for r in ev])))


def paired(rows, events):
    res = []
    for name, r in rows.items():
        if name == MAIN:
            continue
        base = {e['event_id'] for e in events[name] if e['hit']}
        main = {e['event_id'] for e in events[MAIN] if e['hit']}
        diff = {('delta_'+k):rows[MAIN][k]-r[k] for k in
                ('hits','TP','FP','AP','AUROC','F1','recall','FPR','avg_coverage')}
        res.append(dict(reference=name, **diff, new=' '.join(sorted(main-base)),
                        lost=' '.join(sorted(base-main))))
    return res


def evaluate(O, K, V, out, results):
    keep, keys, scores, thresholds, events = results
    with np.load(V/'shared_predictions_hai.npz', allow_pickle=False) as v, np.load(
            O/'thesis_stability/hai/rec/seed_1/test_raw_scores.npz', allow_pickle=False) as rr:
        y0 = v['label']
        equal(y0, rr['label'], '标签顺序不一致')
        require(np.isin(y0,[0,1]).all() and y0.shape == keep.shape, '标签维度或取值')
    y = y0[keep].astype(bool)
    require(y.sum() == y0.sum() == 8947 and len(events) == len({e['id'] for e in events}) == 50,
            '事件或攻击端点数不一致')
    rows, ev = {}, {}
    for method, s in scores.items():
        t = thresholds[method]
        flag = np.zeros(len(keep), bool)
        flag[keep] = s > t
        ev[method] = event_rows(method, flag, keep, keys, events)
        rows[method] = metric_row(method, s, t, y, ev[method])
    # 在给出新方法结论前，验证本地重放和 REF-01 的三行数据。
    with (K/'hai_metrics.csv').open(encoding='utf-8-sig', newline='') as f:
        old = {v['method']:v for v in csv.DictReader(f) if v['file']=='all' and v['mask']=='PURGED64'}
    for method, ref in [('stage_REC','R_real'), ('old_REC_S2','REC+S2'), ('old_REC_S3','REC+S3')]:
        for name, col in [('TP','tp'),('FP','fp'),('hits','event_hits'),('AP','aupr'),('AUROC','auroc'),
                          ('F1','f1'), ('threshold','threshold')]:
            near(rows[method][name], float(old[ref][col]), method+' 与 REF-01 不同 '+name, 1e-6)
    comp = paired(rows, ev)
    csv_write(out/'metrics.csv', list(rows.values()))
    csv_write(out/'events.csv', [e for group in ev.values() for e in group])
    csv_write(out/'changes.csv', comp)
    print('HAI21 PURGED64     TP    FP    AP       F1       命中')
    for m, row in rows.items():
        print(f"{m:20} {row['TP']:5} {row['FP']:5} {row['AP']:.6f} {row['F1']:.6f} {row['hits']}/50")
    j = rows[MAIN]
    rb, old3 = rows['stage_REC'], rows['old_REC_S3']
    d = comp[0]
    require(d['reference']=='stage_REC', '主对照次序')
    ok = j['hits'] > rb['hits'] and not d['lost'] and j['TP'] >= rb['TP'] and j['FP'] <= old3['FP']
    print('相对工段 REC，新增', d['new'] or '无', '，丢失', d['lost'] or '无')
    print('预先规定的事件与误报目标', '达到' if ok else '未达到')
    return dict(status='COMPLETED', nature=TAG, primary=MAIN, event_goal=ok,
                new=d['new'], lost=d['lost'], compact_alarm_exact=True,
                note='成功运行与研究目标分开评判。PURGED64 回顾性结果，不是独立外推验证。')


def run(root):
    O = root.resolve()/'outputs'
    D = O/'thesis_diagnostics'
    F = D/'ch4_feasibility/20261229_000743_phase1'
    Q = D/'residual_fusion/20261228_154541_p0r'
    K = D/'ch4_reference/20261229_010137_ref01'
    V = O/'thesis_validity/p1_residual_controls_v6'
    for p in (F,Q,K,V):
        require(p.is_dir(), '未找到 '+str(p)+'。请用 --root 指向保留历史缓存的项目根目录。')
    out = D/'ch4_local_fusion'/datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    out.mkdir(parents=True, exist_ok=False)
    print('结果目录', out, flush=True)
    write_json(out/'protocol.json',dict(primary=MAIN, methods=list(METHODS),
        historical=['old_REC_S2','old_REC_S3'], nature=TAG, data='HAI21 PURGED64',
        design='分解 H 和 C。A 期按目标估计重构误差对应的正常分歧，两侧超出量与重构绝对误差相加。工段内均值，A 期经验上尾，工段间最大值。B 期各自线性 q99，严格大于报警。',
        event_goal='相对工段 REC 无丢失且至少多命中一件、TP 不减、FP 不超过旧 REC+S3。另报所有替代对照的增减。',
        source_sha256=sha(Path(__file__)), numpy=np.__version__))
    try:
        frozen = frozen_normal(F,Q,K,out)
        print('正常参数和阈值已冻结。', flush=True)
        results = test_scores(F,Q,K,V,out,frozen)
        print('逐点分数已写入，开始读取标签。', flush=True)
        decision = evaluate(O,K,V,out,results)
        write_json(out/'decision.json', decision)
    except Exception as e:
        write_json(out/'decision.json',dict(status='FAILED', nature=TAG, error=repr(e)))
        raise


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='HAI21 逐测点重构与双预测融合')
    parser.add_argument('--root', type=Path, default=Path.cwd(), help='默认使用当前工作目录')
    parser.add_argument('--demo', action='store_true', help='仅运行受控样例')
    args = parser.parse_args()
    if args.demo:
        demo()
    else:
        run(args.root)
