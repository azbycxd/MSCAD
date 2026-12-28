"""无需用户数据。验证代数、阈值、时序隔离和配对计数。"""
import unittest
import numpy as np
import mscad_fusion as m


class FusionTests(unittest.TestCase):
    def test_side_identity(self):
        x, a, c = np.random.default_rng(13).normal(size=(3, 500, 4))
        h, k = m.directions(x, a, c)
        d = np.abs(a-c)
        np.testing.assert_allclose(h, (d + np.abs(x-c)-np.abs(x-a))/2, atol=1e-14)
        np.testing.assert_allclose(h+k,d,atol=1e-14)
        self.assertTrue((h >= 0).all() and (k >= 0).all())

    def test_endpoints_and_outside(self):
        x = np.array([0.,5.,10.,-1.,12.])
        a,c = np.zeros_like(x), np.full_like(x,10.)
        h,k = m.directions(x,a,c)
        np.testing.assert_array_equal(h,[10.,5.,0.,10.,0.])
        np.testing.assert_array_equal(m.directions(x,c,a)[0],k)

    def test_equal_predictions(self):
        x = np.arange(4.,dtype=float)
        h,k = m.directions(x,x+100,x+100)
        self.assertTrue((h==0).all() and (k==0).all())

    def test_candidate_direction(self):
        r = np.arange(6.)[:,None]
        gt = np.array([25.,0.])
        lines = {side:m.normal_line(r,g*r) for side,g in zip(('H','C'),gt)}
        x = np.array([[100.],[150.]])
        a,c = np.full_like(x,100.),np.full_like(x,150.)
        parts = m.components(x,a,c)
        self.assertTrue(np.array_equal(m.bonus(parts,lines,np.full_like(x,2.),m.MAIN)[:,0],[0.,50.]))

    def test_constant_and_negative_slope(self):
        r = np.column_stack((np.full(9,.3), np.arange(9.)))
        y = np.column_stack((np.arange(9.), np.arange(8.,-1.,-1.)))
        line = m.normal_line(r,y)
        np.testing.assert_array_equal(line[2],np.zeros(2))
        np.testing.assert_array_equal(m.expected(line,r),np.full_like(r,4.))

    def test_positive_projection(self):
        r = np.arange(7.)[:,None]
        y = r*2+1
        p = m.normal_line(r,y)
        np.testing.assert_allclose(m.expected(p,r),y)
        np.testing.assert_allclose(m.excess(p,r,y-1),0.)
        np.testing.assert_allclose(m.excess(p,r,y+1),1.)

    def test_compact_ties(self):
        for n in [1, 4, 31, 99, 213]:
            rng = np.random.default_rng(n)
            ref = np.sort(rng.integers(0,6,size=(n,4)),axis=0)
            x = rng.integers(-1,9,size=(1000,4))
            e = m.score(ref,x)
            for tau in np.r_[np.unique(e), -1., 1.11, np.inf]:
                np.testing.assert_array_equal(e>tau,(x>m.exact_limits(ref,tau)).any(1))

    def test_mask_protection(self):
        r = np.ones((5,1))
        with self.assertRaises(ValueError):
            m.fit(r, (r,r,r),np.array([0]),np.array([1]),np.array([0,1,2]),np.array([2,3]))
        with self.assertRaises(ValueError):
            m.idx_lookup(['a','b'],['a','a'])

    def test_nonfinite(self):
        r = np.arange(5.)[:,None]
        with self.assertRaises(ValueError):
            m.check_data(r,(r,r,np.full_like(r,np.inf)),np.array([0]),np.array([1]))

    def test_alarm_boundary(self):
        ev = [dict(start=0,end=10,onset=0,offset=9,high=False,id='a'),
              dict(start=10,end=21,onset=10,offset=20,high=False,id='b')]
        flag = np.zeros(21,bool)
        flag[[5,15]] = True
        rows = m.event_rows('x', flag, np.ones(21,bool),dict(time=np.arange(21),file=np.ones(21,int)),ev)
        self.assertEqual([e['hit'] for e in rows],[True,False])

    def test_holdout_independence_and_no_target(self):
        rng = np.random.default_rng(123)
        r = rng.random((800,5))
        p = tuple(rng.standard_normal((800,2)) for _ in range(3))
        t,g = np.array([0,2]),np.array([1,1,2,3,3])
        ia,ib = np.arange(400),np.arange(400,800)
        a,st = m.fit(r,p,t,g,ia,ib)
        stages = m.stage_inputs(r,p,t,g,a)
        np.testing.assert_array_equal(stages[m.MAIN][:,2],stages['stage_REC'][:,2])
        np.testing.assert_array_equal(m.compact_alarm(r,*p,t,g,a,st[m.MAIN][2]),
                                      m.score(st[m.MAIN][0],stages[m.MAIN])>st[m.MAIN][1])
        p[0][ib,:] += 10
        b,altered = m.fit(r,p,t,g,ia,ib)
        for k in a:
            np.testing.assert_array_equal(a[k],b[k])
        for k in st:
            np.testing.assert_array_equal(st[k][0],altered[k][0])

    def test_dropout(self):
        rng = np.random.default_rng(462)
        x,a,c,r = rng.normal(size=(4,200,6))
        r = np.abs(r)
        parts = m.components(x,a,c)
        lines = {side:m.normal_line(r,v) for side,v in parts.items()}
        b = m.bonus(parts,lines,r,m.MAIN)
        self.assertTrue(np.all(b>=0) and np.all(b<=parts['S3']+1e-14))

if __name__=='__main__':
    unittest.main()
