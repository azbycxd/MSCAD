"""Synthetic unit checks. No access to local data or labels."""
import inspect
import numpy as np
from hai_overlap import compare,window_masks,runs,uses,purge,stamp

def single(n,s,seg=None,t=None,dev=None):
    a=np.arange(n)
    return window_masks(a if t is None else t,s,s,[(s,a if dev is None else dev,np.zeros(n) if seg is None else seg)])

def test_prefix_exact64():
    n=43500
    m=single(n,np.arange(n)<43201)
    assert (m['FULL']&~m['EXACT64']).sum()==43138
    assert (m['EXACT64']&~m['PURGED64']).sum()==63
    assert np.flatnonzero(m['PURGED64'])[0]==43264
    assert stamp(43264).endswith('12:01:04')

def test_last_and_middle_union():
    a=np.arange(400)
    m=single(len(a),np.isin(a,[80,120,399]))
    assert runs(m['FULL']&~m['PURGED64'])==[(80,183),(399,399)]
    assert np.array_equal(m['FULL'],m['EXACT64'])
    assert purge(a==399).sum()==1

def test_new_file_gap_reset():
    a=np.arange(200);t=a+(a>=120)*99
    m=single(200,a==119,t=t)
    assert not m['FULL'][120:183].any()
    assert m['PURGED64'][183:].all()
    q=single(200,a<0)
    assert q['PURGED64'][63]

def test_development_split_consecutive():
    a=np.arange(150)
    m=single(150,a>=0,seg=(a>=70).astype(int))
    assert runs(m['EXACT64'])==[(70,132)]
    q=single(150,a>=0,dev=a+(a>=50))
    assert runs(q['EXACT64'])==[(63,112)]

def test_clocks_values_unpaired_duplicate():
    t=np.array([0,1,2,3,3,4,5]);r=np.array([0,1,2,3,7,8])
    x=np.ones((7,79));y=np.ones((6,79));x[1,4]=7;x[2,30]=np.nan
    times,i,j,kind,counts=compare(t,r,x,y)
    assert times.tolist()==[0,1,2,3]
    assert kind.tolist()==['EXACT','DIFFERENT','MISSING','AMBIGUOUS']
    assert counts.tolist()==[79,78,78,-1]
    assert not any(k in inspect.signature(window_masks).parameters for k in ['label','labels','y'])

def test_raw_vs_endpoint_halves():
    u,seg=uses('train1.csv.gz',216001)
    assert seg.sum()==43201
    assert np.char.startswith(u,'Validation_A').sum()==21569
    assert np.char.startswith(u,'Validation_B').sum()==21569
    assert 'Validation_A_gate2' in u
