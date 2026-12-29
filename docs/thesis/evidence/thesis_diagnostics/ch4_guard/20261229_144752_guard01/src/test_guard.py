import unittest
from pathlib import Path
import tempfile
import numpy as np
from examples import manual, replay
import guard as g
import run_guard as run

class Mechanics(unittest.TestCase):
    def test_drift_stable(self):
        v=[2.]*6+list(np.arange(2.5,6.5,.5))+[6.]*14
        self.assertEqual(replay(v,manual())[-1,0],2.)
    def test_persistent(self):
        path=[2]*6+[6]*80
        self.assertEqual(replay(path,manual())[-1,0],6.)
        self.assertEqual(replay(path,manual(),False)[-1,0],2.)
    def test_high_wave(self):
        path=[2]*6+[6,5]*80
        np.testing.assert_equal(replay(path,manual())[:,0],path)
    def test_return(self):
        l,h,f=g.trace_blocks(np.array([2]*5+[6]*7+[2]*4)[:,None],manual())
        self.assertTrue(f[12,0] and not f[13,0])
        self.assertEqual(l[-1,0],h[-1,0])
    def test_later_drift(self):
        path=[2]*6+[6]*8+list(np.arange(6.25,9.25,.25))+[9]*6
        self.assertEqual(replay(path,manual())[-1,0],6.)
    def test_replaced(self):
        path=[2]*6+[4]*6+[9]*6
        self.assertEqual(replay(path,manual())[-1,0],7.)
    def test_precise_phase(self):
        # Test all 16 step phases, including the half-block median case.
        for i in range(g.W):
            x=np.full((g.W*24,1),2.); x[6*g.W+i:]=6.
            y=g.replay(x,np.arange(len(x))==0,manual())
            self.assertEqual(y[-1,0],6.)
    def test_no_foresight(self):
        x=np.random.default_rng(2).uniform(1,8,(409,5))
        s=np.arange(len(x))%233==0
        full=g.replay(x,s,manual(5))
        for i in (1,15,16,17,32,33,47,48,49,78,79,80,81,130,230,233,234,311,408):
            np.testing.assert_equal(full[:i],g.replay(x[:i],s[:i],manual(5)))
    def test_gap(self):
        starts=g.key_starts(np.array(['A','A','A','B','B']),[1,2,4,1,2],[0,1,3,4,5])
        np.testing.assert_equal(starts,[1,0,1,1,0])
        with self.assertRaises(ValueError):
            g.key_starts([0,0],[4,2],[1,2])
    def test_reset(self):
        x=np.full((200,1),5.)
        y=g.replay(x,np.arange(len(x))%100==0,manual())
        self.assertEqual(y[99,0],2.)
        self.assertEqual(y[100,0],5.)
    def test_zero_upper(self):
        p=g.Params(*[np.zeros(1) for _ in range(3)])
        x=[0]*5+[1]*8
        np.testing.assert_equal(replay(x,p)[:,0],x)
    def test_protection_nesting(self):
        m=np.random.default_rng(8).uniform(0,15,(2000,20))
        b,h,on=g.trace_blocks(m,manual(20))
        self.assertTrue(np.all((h>=0) & (b>=h)))
        self.assertTrue(np.all(h[~on]==b[~on]))
    def test_affine(self):
        rng=np.random.default_rng(3)
        m=rng.random((2000,4))*10.
        for slope in [-.125,.125,2.]:
            z=m+np.arange(len(m))[:,None]*slope
            np.testing.assert_allclose(g.affine_error(z),g.affine_error(m),atol=1e-10)
            self.assertTrue(np.all(g.edges(z)[-1]<=g.affine_error(m)+1e-10))
    def test_swap(self):
        a=np.array([2]*6+list(np.arange(2.5,6.5,.5))+[6]*8+[2]*16)
        b=np.array([2]*(len(a)-16)+[6]*16)
        pair=np.stack([a,b],axis=1)
        before=replay(pair.mean(axis=1),manual())[:,0]
        after=replay(pair,manual(2)).mean(axis=1)
        self.assertEqual(before[-1],before[-17])
        self.assertEqual(after[-1]-after[-17],2.)
    def test_online(self):
        rng=np.random.default_rng(37)
        x=np.repeat(rng.random((260,10))*12,g.W,axis=0)+rng.random((260*g.W,10))*.1
        s=np.arange(len(x))%997==0
        stream=g.Streaming(manual(10))
        actual=np.stack([stream.step(v,start) for v,start in zip(x,s)])
        np.testing.assert_allclose(actual,g.replay(x,s,manual(10)),atol=1e-12,rtol=0.)
    def test_short(self):
        with self.assertRaises(ValueError):
            g.estimate(np.ones((100,1)),np.arange(100)%50==0)

class Protocol(unittest.TestCase):
    def test_contrib(self):
        r=np.array([[1.,2.,6.]])
        y=g.pack(r,[[2,6]],[3,1],[1,0],[1,2,1])
        np.testing.assert_equal(g.aggregate(y,[1,0],[1,2,1]),[[3.5,2.,2.5,0.]])
    def test_saturation(self):
        f=g.calibrate(np.zeros((100,2)),np.ones((80,2)))
        self.assertTrue(f['saturated'])
        self.assertEqual(f['b_gt'],0)
        self.assertTrue(np.isinf(f['cuts']).all())
    def test_tied_scores(self):
        a=np.column_stack((np.repeat([0.,1.,2.],100),np.zeros(300)))
        b=a.copy()
        f=g.calibrate(a,b)
        z=np.array([[2.,0.],[2.1,0.],[1.,0.],[0.,.01]])
        np.testing.assert_equal(g.assess(f['ref'],z)>f['tau'],np.any(z>f['cuts'],axis=1))
    def test_bad_data(self):
        with self.assertRaises(ValueError):
            g.matrix([[np.nan]])
        with self.assertRaises(ValueError):
            g.pack([[1,2]],[[1,3]],[0,0],[1,1],[0,0])
        with tempfile.TemporaryDirectory() as folder:
            p=Path(folder)/'labels.npz'
            run.save(p,attack=np.ones(25))
            with self.assertRaises(ValueError):
                run.data(p,'hai','A')
    def test_locked(self):
        rng=np.random.default_rng(6)
        n=2000
        t=np.array([0,1,3])
        groups=np.array([0,0,1,1,2])
        starts=np.arange(n)%657==0
        y=[]
        for _ in range(3):
            x=rng.uniform(.4,5.,size=(n,8))
            x[1600:,0]+=6.
            y.append(g.compute(x,starts,t,groups,manual(8),manual(6)))
        states={k:g.calibrate(y[0][k],y[1][k]) for k in g.ROWS}
        rows,lk=g.decisions(y[2],states)
        np.testing.assert_equal(rows['MAIN']['flag'],lk['main'])
        self.assertTrue((lk['main']<=lk['raw']).all())
        self.assertTrue((lk['live']<=lk['main']).all())

if __name__=='__main__':
    unittest.main()
