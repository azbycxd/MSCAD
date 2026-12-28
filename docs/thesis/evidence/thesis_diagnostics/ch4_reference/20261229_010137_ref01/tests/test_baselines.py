"""CH4-REF-01 synthetic checks for baseline dependencies."""
import numpy as np
from baselines import dependency

def test_old_endpoint_and_gdn_extra_predecessors():
    shared=np.zeros(180,bool)
    shared[6]=True
    valid,purged,gdn,state=dependency(shared,True)
    assert np.flatnonzero(valid)[0]==64
    assert np.flatnonzero(purged)[0]==70
    assert np.flatnonzero(gdn)[0]==74
    assert not state.any()
    assert np.array_equal(dependency(shared,False)[2],valid & purged)

def test_prefix_and_last_singletons():
    shared=np.zeros(160,bool)
    shared[0]=shared[-1]=True
    valid,purged,gdn,state=dependency(shared,True)
    assert not valid[63] and not purged[63]
    assert gdn[64:67].all() # three fixed zero scores
    assert purged[67] and not gdn[67] and gdn[68]
    assert gdn[-2] and not gdn[-1] and not state.any()

def test_independent_file_reset_and_native_windows():
    a=np.zeros(200,bool);a[78:95]=True
    for shared in (a,np.zeros(200,bool)):
        valid,purged,gdn,state=dependency(shared,True)
        for t in range(63,len(shared)):
            assert purged[t]==(not shared[t-63:t+1].any())
            expected=valid[t] and purged[t] and (t<67 or not shared[t-67:t+1].any())
            assert gdn[t]==expected and state[t]==(expected and not shared[:t+1].any())
