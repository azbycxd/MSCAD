"""RETROSPECTIVE_DIAGNOSTIC. Synthetic inputs only."""
import numpy as np
import pytest

from ties_diag import evidence, summarize, summarize_branch


def _row(rows, score, group='ALL'):
    return next(r for r in rows if r['score'] == score and r['group'] == group)


def test_inclusive_tail_and_constant_reference():
    ge, e = evidence([1, 2, 2, 5], [2, 5, 6, 60])
    np.testing.assert_array_equal(ge, [3, 1, 0, 0])
    np.testing.assert_allclose(10.**(-e), [.8, .4, .2, .2])
    assert e[0] < e[1] < e[2] == e[3]
    ge, e = evidence([2, 2], [1, 2, 3])
    np.testing.assert_array_equal(ge, [2, 2, 0])
    np.testing.assert_allclose(e, [0., 0., np.log10(3)])


@pytest.mark.parametrize('a,x', [([], [1]), ([2, 1], [1]), ([1], [np.inf]),
                                 ([1, np.nan], [1]), ([1], [])])
def test_invalid_input(a, x):
    with pytest.raises(ValueError):
        evidence(a, x)


def test_exact_mixed_ties_and_new_groups():
    y = [0, 1, 0, 1, 1, 0, 1, 0]
    rows = summarize_branch('artificial', y, [1, 1, 2, 2.5, 3, 5, 6, 60], [1, 2, 2, 5])
    raw = _row(rows, 'RAW_REC')
    assert (raw['unique_values'], raw['tie_groups'], raw['tie_points']) == (7, 1, 2)
    cal = _row(rows, 'CAL_REC')
    assert cal['monotone'] and not cal['order_preserved']
    assert (cal['saturated_n'], cal['equal_max_n']) == (2, 1)
    assert (cal['unique_values'], cal['largest_tie'], cal['tie_groups']) == (4, 3, 3)
    assert (cal['mixed_groups'], cal['mixed_points'], cal['mixed_fraction']) == (3, 7, 7/8)
    assert cal['original_tie_only_points'] == 2
    assert (cal['merged_ceiling_points'], cal['merged_other_points']) == (2, 3)
    assert _row(rows, 'CAL_REC', 'NORMAL')['mixed_fraction'] == 3/8
    assert _row(rows, 'CAL_REC', 'ATTACK')['mixed_fraction'] == 4/8


def test_shared_threshold_new_alarms_not_all_raised():
    a = [1, 2, 2, 5]
    tau = -np.log10(.8)
    y = [0, 1, 0, 0, 1]
    rows = summarize('artificial', y, [1, 1, 2, 5, 6], [2, 5, 2, 1, 60], a, a, tau)
    assert len(rows) == 15
    row = _row(rows, 'REC_PLUS_S3')
    assert (row['rec_gt_s3_n'], row['rec_lt_s3_n'], row['rec_eq_s3_n']) == (1, 2, 2)
    assert row['both_saturated_n'] == 1
    assert (row['raised_n'], row['added_alarms_n']) == (2, 1)
    assert _row(rows, 'REC_PLUS_S3', 'NORMAL')['added_alarms_n'] == 0
    assert _row(rows, 'REC_PLUS_S3', 'ATTACK')['added_alarms_n'] == 1
    assert _row(rows, 'CAL_REC')['order_preserved']


def test_unavailable_tau_and_exact_values():
    raw = [1., np.nextafter(1., 2.)]
    rows = summarize('artificial', [0, 1], raw, raw, [1.], [1.], None)
    assert _row(rows, 'RAW_REC')['unique_values'] == 2
    assert _row(rows, 'CAL_S3')['saturated_n'] == 1
    assert 'added_alarms_n' not in _row(rows, 'REC_PLUS_S3')
    with pytest.raises(ValueError):
        summarize_branch('artificial', [0], raw, [1.])
    with pytest.raises(ValueError):
        summarize_branch('artificial', [0, 2], raw, [1.])
