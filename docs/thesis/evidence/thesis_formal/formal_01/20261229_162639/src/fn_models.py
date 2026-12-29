"""FORMAL-01 read-only neural inference adapters. No labels, training or state writing."""
from pathlib import Path
import sys
import numpy as np
import torch
R=Path(__file__).resolve().parents[1]
ROOT=R.parents[3]
BASE=ROOT/'scripts/thesis/01_baseline'
METHODS={'REC':'rec','LSTM-AE':'lstm_ae','USAD':'usad','GDN':'gdn'}
sys.path[:0]=[str(ROOT),str(BASE)]
def weights_path(ds,method,seed=1):
    assert ds in ('hai','swat') and method in METHODS
    if method=='REC':
        assert seed in (1,42,43)
        return ROOT/f'outputs/thesis_stability/{ds}/rec/seed_{seed}/best.pt'
    assert seed==1
    return ROOT/f'outputs/thesis_baselines/{METHODS[method]}/{ds}_state_dict.pt'
def construct_model(ds,method):
    n={'hai':79,'swat':51}[ds]
    if method=='REC':
        from models.backbone_ae import BackboneAE
        return BackboneAE(n,64,32,0.1)
    if method=='LSTM-AE':
        from run_lstm_ae_unified import LSTMAutoencoder
        return LSTMAutoencoder(n)
    if method=='USAD':
        from run_usad_unified import USAD
        return USAD(n)
    if method=='GDN':
        from run_gdn_unified import FrozenGDN
        return FrozenGDN(n)
    raise KeyError(method)
def load_model(ds,method,device,seed=1):
    model=construct_model(ds,method)
    w=torch.load(weights_path(ds,method,seed),map_location='cpu',weights_only=True)
    model.load_state_dict(w['state_dict'] if method=='REC' else w,strict=True)
    return model.to(device).eval()
def standardize(ds,method,params,x):
    # SWaT source physical matrices follow the official float32 cache for all models.
    if ds=='swat' or method=='USAD':
        x=np.asarray(x,dtype=np.float32)
    else:
        x=np.asarray(x,dtype=np.float64)
    if method=='USAD':return x*params['scale']+params['min']
    return ((x-params['mean'])/params['scale']).astype(np.float32,copy=False)
def forward(model,method,batch):
    """[batch,64,c]. Returns [batch,c] errors for REC, predictions for GDN, [batch] MSE otherwise."""
    if method=='REC':return torch.abs(model(batch)-batch)[:,-1,:]
    if method=='LSTM-AE':
        return torch.mean((batch[:,-1,:]-model(batch)[:,-1,:])**2,dim=1)
    if method=='USAD':
        n=batch.shape[0]
        w1,_,w3=model.outputs(batch.reshape(n,-1))
        x=batch[:,-1,:]
        return torch.mean(0.5*(x-w1.reshape(n,64,model.channels)[:,-1,:])**2+0.5*(x-w3.reshape(n,64,model.channels)[:,-1,:])**2,dim=1)
    if method=='GDN':return model(batch.transpose(1,2))
    raise KeyError(method)
