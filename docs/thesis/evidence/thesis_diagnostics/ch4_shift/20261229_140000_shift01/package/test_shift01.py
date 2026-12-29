"""仅合成测试。运行 python -B -m unittest -v test_shift01。"""
import unittest
import numpy as np
from numpy.testing import assert_array_equal as eq, assert_allclose as near

from shift01 import (BLOCK, MODES, Background, _update, starts_from_keys,
                     fit_background, replay, stage_pair, mean_A, evidence,
                     exact_limits, freeze, predict)


def blocks(rows):
    return np.repeat(np.asarray(rows, dtype=float)[:, None, :], BLOCK, axis=0)


def start(x):
    return np.arange(len(x)) == 0


def unit_bg(q=(1., 1.)):
    return Background(np.array([[2., 1.]]), np.array([q], dtype=float))


def series(rows, mode, q=(1., 1.)):
    x = blocks(rows)
    return replay(x, start(x), unit_bg(q), mode)[::BLOCK, 0]


class Shift(unittest.TestCase):
    def test_static_pool_and_denominator(self):
        r = np.array([[1., 3., 9., 5.], [2., 4., 10., 6.]])
        d = np.array([[8., 2.], [4., 4.]])
        # 通道 3 与 0 属于工段 1，通道 2 无目标，顺序不同于 REC
        x = stage_pair(r, d, mean_A(d), [3, 0], [1, 1, 2, 1])
        near(x[:, 0], [[3, 2/3], [4, 1/3]])
        near(x[:, 1], [[9, 0], [10, 0]])
        ref = Background(np.ones((2, 2)), np.ones((2, 2)))
        near(replay(x, start(x), ref, "static"), x.sum(axis=2))

    def test_reject_bad_target(self):
        r, d = np.ones((5, 3)), np.ones((5, 2))
        for j in ([0, 0], [-1, 1], [1, 3], [0.1, 1.5]):
            with self.assertRaises(ValueError):
                stage_pair(r, d, mean_A(d), j, [1, 2, 3])

    def test_gap_split(self):
        s = starts_from_keys([1, 1, 1, 1, 2, 2], [1, 2, 9, 10, 1, 2], [20, 21, 22, 25, 30, 31])
        eq(s, [1, 0, 1, 1, 1, 0])
        with self.assertRaises(ValueError):
            starts_from_keys([1, 1], [3, 2], [10, 11])

    def test_fit_no_crossing_or_partial(self):
        x = np.concatenate([blocks([[1, 1], [2, 3]]), blocks([[99, 99]])[:5],
                            blocks([[100, 81], [101, 83]])])
        s = start(x)
        s[2*BLOCK + 5] = True
        bg = fit_background(x, s)
        eq(bg.center, [[51., 42.]])
        eq(bg.limit, [[1., 2.]])
        with self.assertRaises(ValueError):
            fit_background(x[:BLOCK], s[:BLOCK])

    def test_jump_plateau_vs_catchup(self):
        rows = [[2, 1]] + [[6, 1.5]] * 7
        eq(series(rows, "static"), [3] + [7.5]*7)
        eq(series(rows, "free"), [3, 7.5] + [3]*6)
        eq(series(rows, "own"), [3, 7.5] + [6]*6)
        eq(series(rows, "catchup"), [3, 7.5, 6.375, 5.25, 4.125, 3, 3, 3])
        eq(series(rows, "joint"), [3, 7.5] + [6.375]*6)

    def test_ramp_same_endpoint(self):
        rows = [[2, 1], [3, 1.125], [4, 1.25], [5, 1.375], [6, 1.5], [6, 1.5]]
        eq(series(rows, "joint"), [3., 4.125, 4.125, 4.125, 4.125, 3.])
        eq(series(rows, "joint"), series(rows, "free"))

    def test_release_and_nonnegative(self):
        rows = [[2, 1], [6, 1.5], [0.25, 0], [2, 1], [2, 1]]
        eq(series(rows, "joint"), [3., 7.5, 0., 3., 3.])

    def test_cold_start_and_tail(self):
        x = blocks([[6, 1.5]]*3)[:BLOCK + 7]
        y, log = replay(x, start(x), unit_bg(), "joint", True)
        eq(y[:BLOCK, 0], np.full(BLOCK, 7.5))
        eq(y[BLOCK:, 0], np.full(7, 6.375))
        self.assertIsNone(log[-1][-1])

    def test_reset(self):
        x = blocks([[6., 1.5]]*3)
        s = start(x)
        s[BLOCK] = True
        eq(replay(x, s, unit_bg(), "joint")[::BLOCK, 0], [7.5, 7.5, 6.375])

    def test_zero_allowance_frozen_not_veto(self):
        rows = [[2, 1], [3, 10], [3, 10]]
        for mode in ("free", "own", "catchup", "joint"):
            eq(series(rows, mode, (1., 0.)), [3., 13., 12.])

    def test_only_same_stage_upward(self):
        u = np.array([[4., .5], [.25, .5], [2., .1]])
        prev = np.array([[0., 0.], [0., 0.], [3., 0.]])
        new, ratios = _update(u, prev, prev, np.ones_like(u), "joint")
        near(new, [[1., .125], [.25, .5], [2., .1]])
        near(ratios, [[.25, .25], [1., 1.], [1., 1.]])

    def test_causality_all_prefixes(self):
        x = np.random.default_rng(101).exponential(size=(371, 3, 2))
        s = start(x)
        s[169] = True
        bg = fit_background(x, s)
        for name in MODES:
            y = replay(x, s, bg, name)
            for end in [1, 63, 64, 65, 128, 169, 170, 233, 370]:
                eq(replay(x[:end], s[:end], bg, name), y[:end])

    def test_rare_severe_point_not_clipped(self):
        x = blocks([[2., 1.]]*3)
        x[3, 0, 0] = 1e6
        y = replay(x, start(x), unit_bg(), "joint")
        self.assertEqual(y[3, 0], 1e6+1)
        eq(y[BLOCK:, 0], np.full(2*BLOCK, 3.))

    def test_ties_and_strict_limit(self):
        ref = np.array([[0., 2.], [1., 2.], [1., 3.], [2., 4.]])
        j = np.array([[1., 2.], [1.5, 2.], [1., 3.], [2., 4.], [5., 5.]])
        sc = evidence(ref, j)
        near(sc, -np.log10(np.array([4., 2., 3., 2., 1.])/5))
        for t in np.r_[sc, -.1, 5.]:
            eq(sc > t, np.any(j > exact_limits(ref, t), axis=1))

    def test_order_and_locked_alarm(self):
        rng = np.random.default_rng(20261229)
        x = rng.integers(0, 17, size=(4319, 5, 2)).astype(float)
        s = start(x)
        s[[1, 20, 680, 3077]] = True
        bg = Background(np.ones((5, 2)), np.array([[0., 0.1], [1., 1.], [.2, .1],
                        [2., .3], [2., 3.]]))
        mats = [replay(x, s, bg, mode) for mode in ("free", "own", "joint", "static")]
        ref = np.sort(mats[-1][:1024], axis=0)
        for left, right in zip(mats[:-1], mats[1:]):
            self.assertTrue(np.all(left <= right + 1e-12))
            self.assertTrue(np.all(evidence(ref, left) <= evidence(ref, right)))

    def test_independent_reference_scalar(self):
        rng = np.random.default_rng(23)
        x = rng.uniform(0, 4, (8102, 3, 2))
        s = start(x)
        s[2611] = True
        bg = Background(np.ones((3, 2)), np.array([[0., .3], [.1, .1], [.1, .5]]))
        got = replay(x, s, bg, "joint")
        want = np.empty_like(got)
        for g in range(3):
            for t in range(len(x)):
                if s[t]:
                    acc = []
                    h = [0., 0.]
                    prev = [0., 0.]
                want[t, g] = sum(max(0., x[t,g,b]-h[b]) for b in range(2))
                acc.append(x[t, g])
                if len(acc) == BLOCK:
                    u = [max(0., np.median([v[b] for v in acc]) - bg.center[g,b]) for b in range(2)]
                    a = [max(0., u[b] - prev[b]) for b in range(2)]
                    rate = min([1.] + [bg.limit[g,b]/a[b] for b in range(2)
                                      if a[b] > 0 and bg.limit[g,b] > 0])
                    h = [min(u[b], h[b]+rate*a[b]) if bg.limit[g,b] > 0 else 0. for b in range(2)]
                    prev = u
                    acc = []
        near(got, want, rtol=0, atol=1e-12)

    def test_freeze_and_predict(self):
        rng = np.random.default_rng(32)
        xa, xb, xt = [rng.exponential(size=(n, 4, 2)) for n in [2048, 1012, 5300]]
        for mode in MODES:
            state = freeze(xa, start(xa), xb, start(xb), mode)
            sc, flag, j = predict(xt, start(xt), state)
            eq(flag, np.any(j > state.cuts, axis=1))
            eq(sc, evidence(state.ref, j))
            self.assertEqual(state.b_count, len(xb))
            self.assertTrue(np.isfinite(state.tau))

    def test_invalid_input(self):
        x = blocks([[1.,2.]]*3)
        with self.assertRaises(ValueError):
            replay(x, np.zeros(len(x), dtype=bool), unit_bg(), "joint")
        x[1, 0, 0] = np.nan
        with self.assertRaises(ValueError):
            replay(x, start(x), unit_bg(), "joint")


if __name__ == "__main__":
    unittest.main()
