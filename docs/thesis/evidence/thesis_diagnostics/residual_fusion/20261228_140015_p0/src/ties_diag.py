"""RETROSPECTIVE_DIAGNOSTIC. Exact-value tests for §5.2 of the audit.

Groups are defined on the full set of legal endpoints. NORMAL and ATTACK rows
project those same groups onto each class. For example, one point of each class
in a mixed tie contributes one point in each class row and two in ALL.
mixed_fraction always uses total_n. Other endpoint rates use the row's n.
"""
import numpy as np

TAG = 'RETROSPECTIVE_DIAGNOSTIC'


def _vector(values):
    a = np.asarray(values, dtype=np.float64)
    if a.ndim != 1 or a.size == 0 or not np.isfinite(a).all():
        raise ValueError("Expected a finite, non-empty vector")
    return a


def _labels(y):
    labels = _vector(y)
    if not np.isin(labels, [0, 1]).all():
        raise ValueError("Labels must be 0 or 1")
    return labels.astype(np.int8)


def evidence(ordered, values):
    """Return inclusive upper counts and evidence, given sorted Normal A."""
    ordered, values = _vector(ordered), _vector(values)
    if np.any(ordered[1:] < ordered[:-1]):
        raise ValueError("A reference must be sorted")
    ge = ordered.size - np.searchsorted(ordered, values, side='left')
    if not np.array_equal(ge == 0, values > ordered[-1]):
        raise ArithmeticError("Saturation test failed")
    e = -np.log10((1.0 + ge) / (ordered.size + 1.0))
    return ge, e


def _fraction(k, n):
    return int(k) / int(n) if n else None


def _rate(row, name, count):
    row[name + '_n'] = int(count)
    row[name + '_fraction'] = _fraction(count, row['n'])


def _score_rows(dataset, y, score, x, *, branch, raw=None, ordered=None, ge=None,
                comparisons=None, tau=None):
    if x.shape != y.shape:
        raise ValueError("Scores and labels must be aligned before tie analysis")
    levels, inverse, counts = np.unique(x, return_inverse=True, return_counts=True)
    attacks = np.bincount(inverse[y == 1], minlength=levels.size)
    ties = counts > 1
    mixed = (attacks > 0) & (attacks < counts)
    calibrated = score.startswith('CAL_')
    if calibrated:
        # The smallest and largest raw values identify newly merged groups
        # even when raw scores already contained duplicate values.
        low, high = np.full(levels.size, np.inf), np.full(levels.size, -np.inf)
        np.minimum.at(low, inverse, raw)
        np.maximum.at(high, inverse, raw)
        if np.any(high[:-1] >= low[1:]):
            raise ArithmeticError("ECDF lost monotonicity or split a raw tie")
        merged = low != high
        upper = low > ordered[-1]
        if not np.array_equal(upper[inverse], ge == 0):
            raise ArithmeticError("Saturated endpoints not isolated by score")
        if np.any(merged & ~ties):
            raise ArithmeticError("Merged group without ties")
    rows = []
    for group, group_counts in [('ALL', counts), ('NORMAL', counts-attacks), ('ATTACK', attacks)]:
        n = int(group_counts.sum())
        present = group_counts > 0
        mask = slice(None) if group == 'ALL' else y == int(group == 'ATTACK')
        row = dict(audit_label=TAG, dataset=dataset, score=score, branch=branch,
                   group=group, n=n, total_n=int(y.size),
                   grouping='EXACT_GLOBAL_SCORE_PROJECTED_TO_LABEL',
                   unique_values=int(present.sum()),
                   largest_tie=int(group_counts[ties].max(initial=0)),
                   largest_group=int(group_counts.max(initial=0)))
        def group_stats(prefix, use):
            row[prefix + '_groups'] = int(np.count_nonzero(use & present))
            row[prefix + '_points'] = int(group_counts[use].sum())
            row[prefix + '_fraction'] = _fraction(row[prefix + '_points'], n)
        group_stats('tie', ties)
        group_stats('mixed', mixed)
        row['mixed_fraction_within_group'] = row['mixed_fraction']
        row['mixed_fraction'] = _fraction(row['mixed_points'], y.size)
        if ordered is not None:
            row.update(reference_n=int(ordered.size), reference_min=float(ordered[0]),
                       reference_max=float(ordered[-1]), ceiling=float(np.log10(ordered.size + 1)))
            _rate(row, 'saturated', np.count_nonzero(ge[mask] == 0))
            _rate(row, 'equal_max', np.count_nonzero(raw[mask] == ordered[-1]))
            _rate(row, 'below_max', np.count_nonzero(raw[mask] < ordered[-1]))
            if row['below_max_n'] + row['equal_max_n'] + row['saturated_n'] != n:
                raise ArithmeticError("Reference boundary count mismatch")
        if calibrated:
            row.update(monotone=True, order_preserved=not bool(merged.any()))
            group_stats('merged', merged)
            group_stats('merged_ceiling', merged & upper)
            group_stats('merged_other', merged & ~upper)
            group_stats('original_tie_only', ties & ~merged)
            group_stats('original_tie_only_ceiling', ties & ~merged & upper)
            group_stats('original_tie_only_other', ties & ~merged & ~upper)
            group_stats('mixed_merged', merged & mixed)
            group_stats('mixed_merged_ceiling', merged & mixed & upper)
            group_stats('mixed_merged_other', merged & mixed & ~upper)
            group_stats('mixed_original_tie_only', ties & ~merged & mixed)
            for unit in ('groups', 'points'):
                if row['merged_'+unit] + row['original_tie_only_'+unit] != row['tie_'+unit]:
                    raise ArithmeticError("Original and newly merged tie counts do not reconcile")
        if comparisons is not None:
            row['shared_tau'] = float(tau) if tau is not None else None
            for key, condition in comparisons.items():
                _rate(row, key, np.count_nonzero(condition[mask]))
            if row['rec_gt_s3_n'] + row['rec_lt_s3_n'] + row['rec_eq_s3_n'] != n:
                raise ArithmeticError("Branch dominance partition mismatch")
            if n and abs(sum(row[k+'_fraction'] for k in ('rec_gt_s3','rec_lt_s3','rec_eq_s3'))-1) > 1e-15:
                raise ArithmeticError("Branch dominance fractions do not sum to one")
            if row['rec_lt_s3_n'] != row['raised_n']:
                raise ArithmeticError("Unexpected raised-score count")
        rows.append(row)
    return rows


def _branch(dataset, y, raw, ordered, branch):
    if branch not in {'REC', 'S3'}:
        raise ValueError("Unexpected diagnostic branch")
    raw, ordered = _vector(raw), _vector(ordered)
    ge, cal = evidence(ordered, raw)
    rows = []
    for name, val in [('RAW_', raw), ('CAL_', cal)]:
        rows.extend(_score_rows(dataset, y, name + branch, val, branch=branch,
                                raw=raw, ordered=ordered, ge=ge))
    return rows, ge, cal


def summarize_branch(dataset, labels, raw, ordered, branch='REC'):
    """Single-branch diagnostics when the other branch cannot be verified."""
    return _branch(dataset, _labels(labels), raw, ordered, branch)[0]


def summarize(dataset, labels, raw_rec, raw_s3, ordered_rec, ordered_s3, tau):
    y = _labels(labels)
    r, ge_r, er = _branch(dataset, y, raw_rec, ordered_rec, 'REC')
    s, ge_s, es = _branch(dataset, y, raw_s3, ordered_s3, 'S3')
    fused = np.maximum(er, es)
    comparisons = {'rec_gt_s3': er > es, 'rec_lt_s3': er < es, 'rec_eq_s3': er == es,
                   'both_saturated': (ge_r == 0) & (ge_s == 0), 'raised': fused > er}
    if tau is not None:
        if not np.isscalar(tau) or not np.isfinite(tau):
            raise ValueError("Invalid shared threshold")
        ar, a3, af = er > tau, es > tau, fused > tau
        if not np.array_equal(af, ar | a3) or np.any(ar & ~af):
            raise ArithmeticError("Shared threshold union violated")
        comparisons.update(added_alarms=af & ~ar, rec_only_alarm=ar & ~a3,
                           both_alarm=ar & a3, neither_alarm=~af, fusion_alarm=af,
                           raised_without_added_alarm=(fused > er) & ~(af & ~ar))
    return r + s + _score_rows(dataset, y, 'REC_PLUS_S3', fused, branch='FUSION',
                               comparisons=comparisons, tau=tau)
