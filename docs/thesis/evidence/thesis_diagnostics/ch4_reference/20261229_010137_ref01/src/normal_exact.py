"""CH4-REF-01 fixed normal references. No model, fitting or test label."""
from refcommon import *
def q99(x,axis=None):return np.quantile(x,.99,axis=axis,method='linear')
def cap_values(x):
    req(x.ndim==2 and np.isfinite(x).all() and x.min()>=0,'finite errors')
    return q99(x.astype('f8',copy=False),axis=0)
def cap_score(x,c):
    req(x.ndim==2 and x.shape[1:]==c.shape and np.isfinite(c).all() and np.isfinite(x).all() and min(c.min(),x.min())>=0,'finite matrix')
    limit=np.where(c>0,c,np.inf)
    return np.minimum(x,limit).mean(axis=1,dtype='f8')
def alarm(s,t):return np.greater(s,t)
def tail(a,x):
    req(np.all(np.diff(a)>=0) and np.isfinite(x).all(),'tail')
    p=(1.+len(a)-np.searchsorted(a,x,side='left'))/(1.+len(a))
    return p,-np.log10(p),x>a[-1]
def ab(key):
    isA=np.zeros(len(key),bool)
    for i in np.unique(key[:,0]):
        idx=np.flatnonzero(key[:,0]==i);req(np.all(np.diff(key[idx,1])==1),'normal segment')
        isA[idx[:len(idx)//2]]=True
    return np.flatnonzero(isA),np.flatnonzero(~isA)
def describe(x,tau):
    u,n=np.unique(x,return_counts=True)
    return dict(n=len(x),threshold=tau,above=int((x>tau).sum()),rate=float(np.mean(x>tau)),at_threshold=int((x==tau).sum()),unique=len(u),ties_at_repeated_values=int(n[n>1].sum()),max_tie=int(n.max()),largest_tie_fraction=float(n.max()/len(x)),minimum=float(u[0]),maximum=float(u[-1]),array=meta(x))
def build(d):
    f,g=load_F(d);path=F/f'cache/{d}_normal.npz'
    req(f['file_hash']==sha(path) and g['cache']==sha(F/f'cache/{d}_verified.npz') and g['status']=='COMPLETED','FEAS')
    req(f['diagnostics']['max_abs']==g['rec']['max_abs']==0 and f['diagnostics']['evidence']==g['rec']['evidence']=='NATIVE_EXACT','REC prior')
    with np.load(path) as z:
        n={k:z[k] for k in ['key','time','R','r','a','b','ref_R']}
        for k,v in n.items():pin(v,f['cache'][k],k)
    a,b=ab(n['key']);names=f['map']['columns']
    req((len(a),len(b))==((92067,92067) if d=='hai' else (49468,49469)) and np.array_equal(a,n['a']) and np.array_equal(b,n['b']),'A/B order')
    req(n['r'].shape==(len(a)+len(b),len(names)) and np.array_equal(n['ref_R'][:,0],np.sort(n['R'][a])),'R reference')
    original=n['R'][b];lim=cap_values(n['r'][a]);limited=cap_score(n['r'][b],lim)
    # Follow CH4 src/normal_ch4.py exactly: full validation q99 precedes float64 cast.
    with np.load(O/f'thesis_stability/{d}/rec/seed_1/validation_raw_scores.npz') as orig:
        source=orig['endpoint_mae'] if d=='hai' else np.load(O/'thesis_s6_swat_phenomenon_audit/a0_validation_scores.npy')
        req(np.array_equal(source,n['R']) and np.array_equal(source,orig['endpoint_mae']),'validation origin')
        log(d,'normal original source',source.dtype,float(q99(source)),'f64 diagnostic',q99(n['R']),'B',q99(original))
        req(q99(original)==f['thresholds']['R_raw']['value'] and float(q99(source))==f['history']['RAW_REC'],'fixed R')
    pin(original,f['thresholds']['R_raw']['B'],'R B')
    base=describe(original,q99(original));alt=describe(limited,q99(limited))
    ret=dict(source=str(path),sha256=sha(path),normal_columns=names,targets=f['map']['targets'],a_count=len(a),b_count=len(b),a_keys=meta(n['key'][a]),b_keys=meta(n['key'][b]),a_time=meta(n['time'][a]),b_time=meta(n['time'][b]),a_errors=meta(n['r'][a]),limits=lim.tolist(),limits_meta=meta(lim),zero_exceptions=[names[i] for i in np.flatnonzero(lim==0)],raw=base,cap=alt,original_historical_tau=f['history']['RAW_REC'],FEAS_E1=f['thresholds'],FEAS_refs={k:v for k,v in f['cache'].items() if k.startswith('ref_')})
    if d=='hai':
        norm=js(Q/'normal_freeze.json');g0=loadnp(Q/'hai_normal_only.npz')
        req(norm['normal_sha256']==sha(Q/'hai_normal_only.npz') and norm['status']=='COMPLETED','Q normal')
        for k,v in g0.items():pin(v,norm['normal_hashes'][k],k)
        for k,ix in [('A_keys',a),('B_keys',b)]:req(np.array_equal(g0[k],n['key'][ix]),k)
        req(np.array_equal(g0['ECDF_R'],n['ref_R'][:,0]),'shared REC')
        req(norm['target_order']==f['map']['targets'],'frozen target names')
        stats=[x for x in rows(V/'normal_stats.csv') if x['dataset']=='hai' and x['main_frozen_target']=='True']
        taus={}
        for s in ('S1','S2','S3'):
            group=[x for x in stats if x['score']==s]
            req(len(group)==len(names0:=f['map']['targets']) and {x['target'] for x in group}==set(names0),s+' targets')
            vals=set(float(x['aggregate_q99_threshold']) for x in group);req(len(vals)==1,s)
            taus[s]=vals.pop()
        req(taus['S2']==norm['raw_s2_q99']==f['history']['RAW_S2'] and taus['S3']==norm['raw_s3_q99']==f['history']['RAW_S3'],'branch tau')
        for i in [2,3]:
            x=np.maximum(g0['E_R_B'],g0[f'E_{i}_B'])
            req(np.array_equal(x,g0[f'F{i}_B']) and q99(x)==norm['tau_'+str(i)],'fusion B')
            taus['REC+S'+str(i)]=q99(x)
        ret.update(HAI_tau=taus,normal_stats=sha(V/'normal_stats.csv'),P0R=norm['normal_hashes'],P0R_sha256=norm['normal_sha256'],P0R_level=norm['source_level'])
    log(d,len(a),len(b),base['threshold'],alt['threshold'],alt['unique'],ret['zero_exceptions'])
    return ret
def normal():
    guard();info={d:build(d) for d in ['hai','swat']}
    table('cap_limits.csv',[dict(dataset=d,index=j,channel=name,cap=q,keep_uncapped=q==0) for d,r in info.items() for j,(name,q) in enumerate(zip(r['normal_columns'],r['limits']))])
    table('cap_normal_B.csv',[dict(dataset=d,score=k,**r[k]) for d,r in info.items() for k in ['raw','cap']])
    save('receipts/normal.json',datasets=info,labels=False)
def lock():
    guard();n=js(D/'receipts/normal.json')['datasets'];base=js(D/'receipts/baseline.json')['result']
    req(js(D/'receipts/pretests.json')['code']==0,'pretests')
    for name in ['swat','hai']:req(js(D/f'receipts/{name}.json')['result'],'keys')
    hashes={str(p.relative_to(D)):sha(p) for dr in ['src','tests','cache','receipts'] for p in (D/dr).iterdir() if p.is_file()}
    for p in ['protocol.json','input_manifest.json','baseline_inputs.json','cap_normal_B.csv','cap_limits.csv']:hashes[p]=sha(D/p)
    save('normal_freeze.json',datasets=n,original_lock=sha(F/'normal_freeze.json'),artifacts=hashes,baselines=base,labels_used_for_selection=False,gate='Zero changes to original scores, references or alarms. Fixed clipping experiment only.',methods_scope='FULL, EXACT64, PURGED64 and conservative time if needed. Common methods on 68-row effective support plus GDN cumulative prefix conservative. All official HAI scores use unchanged native thresholds. No contact across excluded seconds.')
    save('receipts/lock.json',digest=sha(D/'normal_freeze.json'))
    log('LOCK',sha(D/'normal_freeze.json'))
if __name__=='__main__':run(lock if len(sys.argv)>1 else normal)
