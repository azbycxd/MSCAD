"""Run with python -B test_formal.py <repo root or verified guard.py>."""
from dataclasses import replace
import sys
from pathlib import Path
import unittest
import numpy as np
import formal_core as fc

ROOT=Path(sys.argv.pop(1)) if len(sys.argv)>1 else Path.cwd()
g=fc.guard(ROOT)

def batch(seed,n=1087,c=12,t=7,ng=4):
    rng=np.random.default_rng(seed)
    ii=np.arange(n)
    seg=(ii>=462).astype(np.int64)
    row=ii+63+seg*333
    return fc.Batch(rng.random((n,c)),rng.random((n,t)),np.arange(t),
                    np.arange(c)%ng,np.array(["P"+str(i) for i in range(c)]),(seg,row,row+67890))

class TestProtocol(unittest.TestCase):
    def setUp(self):
        self.a,self.b,self.t=(batch(i) for i in (16,24,138))
        self.mask=np.ones(len(self.b.r),bool)
        self.mask[:4]=False
        self.mask[462:466]=False
        self.t.r[540:890,:2]+=10
        self.t.d[598:857,4]+=5

    def test_counts(self):
        for ds,nt,nb in (("hai",358468,91962),("swat",449785,49433)):
            v=fc.expected_counts(ds)
            self.assertEqual(v["T_common"],nt)
            self.assertEqual(v["B_common"],nb)
        self.assertEqual(fc.test_spans("hai")[2][1]+67,43268)
        self.assertEqual(fc.spans(np.array([True,True,False,True])),[(0,2),(3,4)])

    def test_borders(self):
        for ns in fc.N_ROWS.values():
            for n in ns:
                t,a,b=fc.normal_split(n)
                self.assertEqual((t[0],t[1],a[1],b[1]),(0,a[0],b[0],n))
        with self.assertRaises(ValueError):
            replace(self.t,keys=(self.t.keys[0]*0,*self.t.keys[1:])).check(g)

    def test_key_integrity(self):
        sub=tuple(k[self.mask] for k in self.t.keys)
        np.testing.assert_array_equal(fc.pick_positions(self.t.keys,sub),np.flatnonzero(self.mask))
        with self.assertRaises(ValueError):
            fc.pick_positions(self.t.keys,(*sub[:2],sub[2]+1))
        with self.assertRaises(ValueError):
            fc.pick_positions(self.t.keys,tuple(k[[1,1,3]] for k in sub))
        with self.assertRaises(ValueError):
            fc.pick_positions(self.t.keys,tuple(k[::-1] for k in sub))

    def test_no_future_or_gap(self):
        fit=fc.fit_stage(g,self.a,self.b,self.mask)
        old=fc.score_stage(g,self.t,fit)
        new=replace(self.t,r=self.t.r.copy())
        new.r[310:462]+=400
        z=fc.score_stage(g,new,fit)
        for u,v in zip(old,z):
            np.testing.assert_array_equal(u[:310],v[:310])
            np.testing.assert_array_equal(u[462:],v[462:])

    def test_original_stage_and_ablations(self):
        for c,t,ng in ((79,54,4),(51,15,6)):
            a,b,x=(batch(i,1087,c,t,ng) for i in (2,12,34))
            mu=a.d.mean(0)
            def agg(y):
                return g.aggregate(g.pack(y.r,y.d,mu,y.target,y.group),y.target,y.group)
            ps=g.estimate(agg(a),a.check(g))
            def original(y):
                return g.compute(g.pack(y.r,y.d,mu,y.target,y.group),y.check(g),y.target,y.group,
                                 g.estimate(g.pack(a.r,a.d,mu,a.target,a.group),a.check(g)),ps)["STAGE"]
            cal=g.calibrate(original(a),original(b)[self.mask])
            for name in fc.PRIMARY:
                model=fc.fit_stage(g,a,b,self.mask,name)
                score,flag,y=fc.score_stage(g,x,model)
                self.assertEqual(int(model["cal"]["n_b"]),self.mask.sum())
                self.assertEqual(y.shape[1],ng if name.endswith("_ONLY") else 2*ng)
                if name=="STAGE":
                    np.testing.assert_array_equal(y,original(x))
                    np.testing.assert_array_equal(score,g.assess(cal["ref"],original(x)))
                    np.testing.assert_array_equal(flag,score>cal["tau"])
                    for k in cal:
                        np.testing.assert_array_equal(cal[k],model["cal"][k])

    def test_same_cuts(self):
        fit=fc.fit_stage(g,self.a,self.b,self.mask)
        hits=fc.locked_effects(g,self.t,fit)
        np.testing.assert_array_equal(hits["stage"],fc.score_stage(g,self.t,fit)[1])
        np.testing.assert_array_equal(hits["r_only"]|hits["j_only"]|hits["both"],hits["stage"])
        self.assertTrue(hits["protection"].any())

    def test_iso_substitution(self):
        a,b,t=self.a,self.b,self.t
        fit=fc.fit_stage(g,a,b,self.mask)
        # Identical evidence must reduce to STAGE, then change only d.
        a2,b2,t2=(replace(v,kind="S2") for v in (a,b,t))
        fit2=fc.fit_stage(g,a2,b2,self.mask,fc.S2)
        for u,v in zip(fc.score_stage(g,t,fit),fc.score_stage(g,t2,fit2)):
            np.testing.assert_array_equal(u,v)
        with self.assertRaises(ValueError):
            fc.fit_stage(g,a,b,self.mask,fc.S2)
        t2=replace(t2,d=t2.d+100)
        old=fc.score_stage(g,t,fit)[2]
        new=fc.score_stage(g,t2,fit2)[2]
        np.testing.assert_array_equal(old[:,:4],new[:,:4])
        self.assertTrue(np.any(old[:,4:]!=new[:,4:]))

    def test_metadata(self):
        names=["P1_STSP"]+["P1_X"+str(i) for i in range(1,79)]
        train=[np.broadcast_to(np.arange(79,dtype=np.float64),(fc.normal_split(n)[0][1],79))
               for n in fc.N_ROWS["hai"]]
        # Different constants per file on some channels exercise the count rule.
        for i in range(3):
            z=np.arange(79,dtype=np.float64)
            z[0]+=i/10
            z[1]+=i
            z[2]+=i/10
            train[i]=np.broadcast_to(z,train[i].shape)
        r=fc.train_schema_hai(names,train)
        self.assertEqual([r[u]["variable_kind"] for u in names[:4]],
                         ["discrete","discrete","uncertain","constant"])
        with self.assertRaises(ValueError):
            fc.train_schema_hai(names,[train[0][:-1]]+train[1:])

    def test_wrong_calibration_mask(self):
        mask=self.mask.copy()
        mask[0]=True
        with self.assertRaises(ValueError):
            fc.fit_stage(g,self.a,self.b,mask)

    def test_map(self):
        fit=fc.fit_stage(g,self.a,self.b,self.mask)
        with self.assertRaises(ValueError):
            fc.score_stage(g,replace(self.t,target=self.t.target[::-1]),fit)

    def test_no_response_and_ties(self):
        for s in (self.a,self.b,self.t):
            s.r.fill(0.)
            s.d.fill(0.)
        fit=fc.fit_stage(g,self.a,self.b,self.mask)
        self.assertEqual(fit["cal"]["b_eq"],int(self.mask.sum()))
        self.assertFalse(fc.score_stage(g,self.t,fit)[1].any())
        self.assertEqual(fc.q99(np.ones(42))["b_gt"],0)
        ref=fc.dual_reference(self.a.d)
        np.testing.assert_array_equal(ref[1],np.full(7,1e-6))
        self.assertFalse(fc.dual_score(self.b.d,ref).any())

    def test_event(self):
        for k,hit in ((11,False),(12,True)):
            row=fc.event_counts(np.arange(119)<k)
            self.assertEqual(row["hit"],hit)
        self.assertIsNone(fc.event_counts(np.array([],dtype=bool))["hit"])
        self.assertEqual(fc.event_counts(np.arange(5)>=2)["second_coverage"],1.)

if __name__=="__main__":
    unittest.main(verbosity=2)
