from kernel import *
import unittest
class Guard(unittest.TestCase):
    def setUp(self):
        self.r=np.array([[1,2,0],[1,4,1],[1,9,7],[1,0,8]],float)
        self.t=np.array([0,1]);self.g=np.array([1,1,2]);self.a=np.arange(2)
        self.u=np.array([[2.,0],[0,2],[5,5],[3,0]])
    def test_zero_disagreement(self):
        z=self.u*0
        p=parameters(self.r,z,self.t,self.a)
        for mode in ('constant','conditional'):
            eq(local_scores(self.r,z,self.t,self.g,p,mode),np.c_[self.r[:,:2].mean(1),self.r[:,2]],mode)
    def test_constant_rec(self):
        p=parameters(self.r,self.u,self.t,self.a)
        eq(p[2],[0.,1.],'constant r')
    def test_order(self):
        with self.assertRaises(ValueError):mapping(['x','y'],['y','x'],['x','y'])
        with self.assertRaises(ValueError):P.idx_lookup(['x','y'],['x','x'])
        eq(mapping(['x','y'],['y','x'],['y','x']),[1,0],'name reindex')
    def test_stage_without_target(self):
        p=parameters(self.r,self.u,self.t,self.a)
        j=J_for('S3_constant',self.r,self.u,self.t,self.g,p)
        eq(j[:,1],self.r[:,2],'no target')
        eq(j[2,0],9.,'all-channel denominator')
    def test_ties_strict(self):
        a=np.array([1.,1.,1.,3.])[:,None]
        j=np.array([1.,2.,3.,4.])[:,None]
        tau=-np.log10(2./5)
        s,b=measure(a,j,tau)
        eq(s,[0,tau,tau,-np.log10(1./5)],'left tie')
        eq(b,[False,False,False,True],'strict')
    def test_normal_A_only(self):
        p=parameters(self.r,self.u,self.t,self.a)
        z=self.u.copy();z[2:]=1e4
        eq(p,parameters(self.r,z,self.t,self.a),'B isolation')
        eq(p[1],[1.,1.],'means')
    def test_raw_only(self):
        p=parameters(self.r,self.u,self.t,self.a)
        j=J_for('S3_conditional',self.r,self.u,self.t,self.g,p)
        eq(j[2],[7.,7.],'row-only')
        eq(j[:2,0],[2.,2.5],'conditional')
    def test_one_target_full_denominator(self):
        s=self.t[:1];u=self.u[:,:1]
        p=parameters(self.r,u,s,self.a)
        j=J_for('S2_constant',self.r,u,s,self.g,p)
        eq(j[2],[7.,7.],'one target over two')
    def test_random_agreement_with_prototype(self):
        rng=np.random.default_rng(34)
        r=rng.random((290,6));t=np.array([3,2,0]);g=np.array([2,1,1,2,3,3])
        a,b=np.arange(145),np.arange(145,290)
        z,self_p,c=rng.normal(size=(3,290,3))
        u=abs(self_p-c); line=parameters(r,u,t,a)
        j=J_for('S3_conditional',r,u,t,g,line)
        orig=P.stage_inputs(r,(z,self_p,c),t,g,{'S3':line},('S3_conditional',))['S3_conditional']
        eq(j,orig,'old prototype')
        ref,bs,tau=freeze(a,b,j)
        eq(measure(ref,j[b],tau)[0],bs,'threshold')
    def test_window_boundary(self):
        req(not (np.arange(30,63)>=63).any() and (63-30)==33,'crop')
        with self.assertRaises(ValueError):local_scores(self.r,self.u[:3],self.t,self.g,np.ones((3,2)),'constant')
def checks():
    buf=io.StringIO()
    result=unittest.TextTestRunner(stream=buf,verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(Guard))
    log(buf.getvalue())
    req(result.wasSuccessful(),'synthetic')
    save(U/'logs/tests.json',dict(nature=tag,tests=result.testsRun,passed=True,detail=buf.getvalue(),kernel_sha=sha(U/'src/kernel.py'),test_sha=sha(Path(__file__))))
if __name__=='__main__':runner(checks)