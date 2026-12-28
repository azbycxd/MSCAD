from base_r import *
from core import hit,union,q99,tau_b,split,crop
import pytest
def test_off_and_wrong_paths():
    for code in ('','OFF','ARCHIVE_ONLY'):
        assert not permitted(code,'hai','normal_validation','predict',True)
    for code in ('HAI_NORMAL_REPLAY','HAI_NORMAL_REFIT'):
        assert not permitted(code,'hai','test','predict',True)
        assert not permitted(code,'swat','normal_validation','predict',True)
        assert not permitted(code,'hai','normal_train','refit',True)
        assert not permitted(code,'hai','normal_validation','predict',False)
        assert permitted(code,'hai','normal_validation','predict',True)
    assert not permitted('HAI_NORMAL_REPLAY','hai','normal_train','refit',False)
    assert permitted('HAI_NORMAL_REFIT','hai','normal_train','refit',False)
@pytest.mark.parametrize('change',['file_code','raw_index','timestamp','valid','is_A'])
def test_key_jumble(change):
    ref=dict(file_code=np.array([1,1,2,2]),raw_index=np.array([31,32,33,34]),timestamp=np.arange(100,104),valid=np.array([True,True,False,False]),is_A=np.array([True,False,True,False]))
    with pytest.raises(ValueError):gate_keys(dict(ref,**{change:ref[change][::-1]}),ref)
def test_offset():
    r={k:np.arange(4) for k in ('file_code','raw_index','timestamp','valid','is_A')}
    with pytest.raises(ValueError):gate_keys(dict(r,raw_index=r['raw_index']+1),r)
def test_wrong_scale():
    d=dict(score='S3',scope='FULL_LEGAL_NORMAL_VALIDATION',main_frozen_target='True')
    with pytest.raises(ValueError):reject_wrong_scale(d,'S2')
def test_equal_tau_and_hit():
    assert not union(np.array([1.]),np.array([1.]),1.)[2][0]
    assert hit(1,10) and hit(16,152) and not hit(15,152)
def test_tolerance():
    from core import Audit
    a=Audit('hai','MOCK')
    with pytest.raises(ValueError):a.compare('gate','toy',np.array([0.]),np.array([1.0000001e-9]),tol=1e-9)
