"""RETROSPECTIVE_DIAGNOSTIC. Synthetic only."""
from core import *
from events import pair,summarize_pairs
import pytest

def test_zero_mad():
    assert robust([5,5,5])==(5.,1e-6)
    for a in [[],[1,np.nan],[np.inf]]:
        with pytest.raises(ValueError):robust(a)
def test_split_and_crop():
    a,b=split(np.arange(8),[5,3]);same(a,[0,1,5],'A');same(b,[2,3,4,6,7],'B')
    for start in (30,63):same(crop(np.arange(start,70),start,70),np.arange(63,70),'offset')
    with pytest.raises(ValueError):crop(np.arange(63,70),30,70)
def test_two_segments():
    expected=(['0','0','1','1'],[63,64,63,64],[0,1,0,1])
    align(*expected,*expected)
    for bad in [(['0','0','0','0'],expected[1],expected[2]),(expected[0],[64,63,63,64],expected[2]),(expected[0],[63,64,63,63],expected[2]),(expected[0],expected[1],[0]*4)]:
        with pytest.raises(ValueError):align(*bad,*expected)
    assert partition([1,2,84,85],84,85)==slice(2,4)
    with pytest.raises(ValueError):partition([1,2,84,85],3,83)
def test_named_columns():
    assert columns(['X','B','A'],['A','B'])==[2,1]
    for names in [['X','A'],['B','A','B']]:
        with pytest.raises(ValueError):columns(names,['A','B'])
def test_union_boundary():
    assert hit(1,10) and hit(16,152) and not hit(15,152)
    with pytest.raises(ValueError):hit(0,0)
    x=np.ones(20);y=x.copy();x[0]=2;y[1]=2
    a,b,f=union(x,y,1)
    assert not hit(a.sum(),20) and not hit(b.sum(),20) and hit(f.sum(),20)
    assert f.sum()==2
def test_event_join():
    r=[dict(event_id=i,valid_count=10) for i in range(4)]
    rev=index_by(reversed(r),lambda z:z['event_id'])
    assert all(rev[q['event_id']]==q for q in r)
    with pytest.raises(ValueError):index_by(r+r,lambda z:z['event_id'])
    pairs=[pair(q,'a','b',{'a':(j//2)/10,'b':(j%2)/10},{},'synthetic','test') for j,q in enumerate(r)]
    s=summarize_pairs(pairs,(2,2))
    assert [s[i] for i in ['GAIN','LOSS','BOTH_MISS','BOTH_HIT']]==[1]*4
def test_metrics_and_deltas():
    y=np.array([0,1,0,1]);r=np.array([0,2,3,9]);z=np.array([0,2,2,2])
    a,b,c=[metric(y,v,2) for v in [r,z,np.maximum(z,[0,0,0,4])]]
    assert b['tp']==0 and b['fp']==0 and b['f1']==0
    for k in ('aupr','auroc'):assert decomp(a[k],b[k],c[k])['closure_error']<1e-15
def test_threshold_pairing():
    b=np.array([9.,0.,2.]);s=np.array([0.,8.,2.]);t=np.array([0.,12.,2.])
    assert tau_b(b,s)==np.quantile([9,8,2],.99) and tau_b(b,s)!=tau_b(b,t)
    assert tau_b(b,s)!=max(q99(b),q99(s))
def test_independent_dependencies():
    saved=['events'];calls=[]
    for flags,reason in [((False,True,True),'BLOCKED_MISSING_NORMAL_S2'),((True,False,True),'BLOCKED_MISSING_B'),((True,True,False),'BLOCKED_REPRODUCTION')]:
        assert p01_guard(*flags,lambda:calls.append(1))==reason
    assert stages(False,True,True)==('COMPLETED','BLOCKED') and stages(True,False,True)==('PARTIAL','BLOCKED')
    assert saved==['events'] and not calls
    assert p01_guard(True,True,True,lambda:'proceed')=='proceed'
