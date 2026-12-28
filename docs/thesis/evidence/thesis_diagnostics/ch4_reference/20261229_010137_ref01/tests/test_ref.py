from metrics_ref import *
from cap_ref import changes
import pytest
def test_normal_halves():
    keys=np.array([[1,1],[1,2],[1,3],[2,1],[2,2]])
    a,b=ab(keys); assert list(a)==[0,3] and list(b)==[1,2,4]
def test_equality_at_tau():
    assert alarm(np.array([.5,np.nextafter(.5,1.)]),.5).tolist()==[False,True]
def test_cap_zero():
    a=np.array([[0.,2.],[0.,2.]])
    c=cap_values(a)
    assert cap_score(np.array([[10.,20.]]),c)[0]==6
    with pytest.raises(ValueError):cap_score(np.array([[np.nan,5.]]),c)
def test_label_separation():
    x=np.arange(60).reshape(20,3).astype('f4');c=cap_values(x[:6]);s=cap_score(x,c);t=q99(s[6:10])
    for y in [np.arange(20)%2,1-np.arange(20)%2]:
        stat(y,s,alarm(s,t),np.ones(20,bool))
        assert np.array_equal(s,cap_score(x,c)) and q99(cap_score(x[6:10],c))==t
def test_runs_history():
    valid=np.array([1,1,0,1,1,1,1],bool);f=np.array([1,1,1,1,2,2,2]);i=np.arange(7);t=i+[0,0,0,0,0,0,2]
    assert predecessor(f,i,t,valid).tolist()==[False,True,False,False,False,True,False]
    r=risk_runs(np.ones(7,bool),valid,f,i,t);assert r['fp_runs']==4 and r['fp_longest']==2
def test_negative_deletion():
    y=np.array([0,1,0,1]);x=np.array([4.,3.,1.,2.]);a=x>2
    full,kept=[stat(y,x,a,m) for m in [np.ones(4,bool),np.array([False,True,True,True])]]
    for m in [full,kept]:m['event_hits']=1
    deletion(full,kept,[],[])
    assert kept['fp']==0 and kept['aupr']>full['aupr']
    with pytest.raises(ValueError):deletion(full,dict(kept,positive=1),[],[])
def test_closed_event():
    event=dict(id=1,start=0,end=10,onset=3,offset=12,high=False,file_name='x');p=np.arange(10)==9
    k=dict(file=np.ones(10),time=np.arange(3,13))
    one=events_for(p,np.ones(10,bool),k,[event])[0];assert one['hit'] and one['delay_seconds']==9
    none=events_for(p,np.zeros(10,bool),k,[event])[0];assert none['hit'] is None and none['rate'] is None
def test_cap_steps():
    z=changes(np.array([0,0,1,1]),np.ones(4,bool),np.array([1,0,1,0],bool),np.array([0,1,0,0],bool))
    assert z==dict(fp_removed=1,fp_added=1,tp_removed=1,tp_added=0)
