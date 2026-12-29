"""No label or event fields used during normal calibration."""
from kernel import *
def layout(d,f,n):
    parts=[43138,45298,95698] if d=='hai' else [98937]
    offsets=np.cumsum([0]+parts)
    eq([j['points'] for j in f['segments']],parts,d+' normal lengths')
    for i,(j,k) in enumerate(zip(offsets,offsets[1:])):
        seg=f['segments'][i]
        eq(n['key'][j:k,0],np.full(k-j,i),'file ids')
        raw=np.arange(seg['validation_start']+63,seg['end_exclusive'])
        eq(n['key'][j:k,1],raw,'idx normal')
        eq(np.diff(n['time'][j:k]),np.ones(len(raw)-1),'chronology')
        if d=='swat':
            start=int(np.datetime64(js(T25)['normal_source']['first_timestamp'],'s').astype('i8'))
            eq(n['time'],raw+start,'time SWaT Normal')
        for m,p in [('A',n['key'][j:j+(k-j)//2]),('B',n['key'][j+(k-j)//2:k])]:
            eq([p[0,1],p[-1,1]],seg[m],m+' range')
            req(arrsha(p)==seg[m+'_keys']['sha256'],'normal split hash')
    select=np.concatenate([np.arange(s)<s//2 for s in parts])
    eq(n['a'],np.flatnonzero(select),'split A');eq(n['b'],np.flatnonzero(~select),'split B')
    eq([len(n['a']),len(n['b'])],[92067,92067] if d=='hai' else [49468,49469],'split sizes')
def hai_normal(n,names):
    q=js(Q/'normal_freeze.json')
    req(q['source_level']=='RECONSTRUCTED_NORMAL_V6' and q['target_order']==names,'HAI provenance')
    pred=tuple(np.empty((len(n['r']),len(names)),float) for _ in range(3))
    cursor=0
    for i,seg in enumerate(q['segments']):
        p=f'normal/train{i+1}_validation_predictions.npz'
        req(q['predictions'][p]['sha256']==sha(Q/p),'normal prediction bytes')
        with np.load(Q/p,allow_pickle=False) as z:
            eq(z['target_order'],names,'normal targets')
            req(str(z['source_file'].item())==seg['file'],'normal name')
            rr=np.arange(seg['validation_start']+30,seg['end_exclusive'])
            eq(z['raw_index'],rr,'raw order')
            v=z['valid'].astype(bool);eq(v,rr>=seg['validation_start']+63,'per-file crop')
            m=int(v.sum());sl=slice(cursor,cursor+m)
            eq(np.column_stack([z['file_code'][v],rr[v]]),n['key'][sl],'Q keys')
            eq(z['timestamp'][v],n['time'][sl],'Q time')
            eq(z['is_A'][v],np.arange(m)<m//2,'Q A');eq(z['is_B'][v],np.arange(m)>=m//2,'Q B')
            for dest,src in zip(pred,['z','pred_self','pred_cross']):dest[sl]=z[src][v]
            cursor+=m
    req(cursor==184134,'Q coverage')
    u={'S2':np.abs(pred[0]-pred[2]),'S3':np.abs(pred[1]-pred[2])}
    near(u['S3'],n['raw_D'],'HAI S3 raw vs F',1e-9)
    ref=loadrefs('hai',names)
    eq(q['normal_parameters']['S3'],ref,'Q/V scale')
    near(calibrated(u['S3'],ref),n['z'],'HAI normal S3 calibration',1e-9)
    back={}
    req(sha(Q/'hai_normal_only.npz')==q['normal_sha256'],'Q freeze')
    with np.load(Q/'hai_normal_only.npz',allow_pickle=False) as z:
        eq(n['key'],z['keys_63'],'Q joint keys')
        for c in ['2','3']:
            x=P.old_branch(pred,q['normal_parameters'],int(c))
            for k in ['a','b']:
                near(x[n[k]],z['D'+c+'_'+k.upper()],'Q old normalized branch',1e-9)
            v=z['F'+c+'_B'];a=z['alarm_F'+c]
            arraycheck(v,q['normal_hashes']['F'+c+'_B'],'B scores');arraycheck(a,q['normal_hashes']['alarm_F'+c],'B flags')
            eq(v,np.maximum(z['E_R_B'],z['E_'+c+'_B']),'B max')
            tau=q['tau_'+c];eq(tau,np.quantile(v,.99,method='linear'),'old q99')
            eq(v>tau,a,'Q actual alarms')
            back['old_REC_S'+c]=info(v,tau)
    return u,pred,back
def swat_normal(n,names):
    p=loadrefs('swat',names)
    with np.load(NY,allow_pickle=False) as z,np.load(NG,allow_pickle=False) as stage:
        can=P.names(z['candidate_names']);req(len(can)==25,'candidates')
        ix=P.idx_lookup(can,names);eq(np.asarray(can)[ix],names,'formal columns')
        raw=z['raw_disagreement'][:,ix]
        req(raw.shape==(98970,15) and np.all(raw>=0) and np.isfinite(raw).all(),'uncropped length')
        cal=calibrated(raw,p)
        eq(cal,z['calibrated_scores'][:,ix],'old calibrated per target')
        eq(cal.max(axis=1),stage['validation_global'],'stage D all normal points')
    eq(n['z'],cal[33:],'F calibrated check only')
    eq(n['raw_D'],raw[33:],'F raw')
    eq(n['D'],cal[33:].max(1),'F max')
    return {'S3':np.ascontiguousarray(raw[33:],dtype=np.float64)}
def normal(d):
    verify_manifest();test=js(U/'logs/tests.json')
    req(test['passed'] and test['kernel_sha']==sha(U/'src/kernel.py'),'pretests')
    f=prior(d);cols,names,t,g=dmap(d)
    with np.load(normpath(d),allow_pickle=False) as src:
        n={k:src[k] for k in ('r','R','key','time','a','b','raw_D','z','D','ref_R_real')}
    for k,v in n.items():arraycheck(v,f['cache'][k],k)
    layout(d,f,n);a=n['a'];b=n['b'];r=n['r']
    eq(r.shape,(len(a)+len(b),len(cols)),'REC dimensions')
    if d=='hai':
        u,pred,state=hai_normal(n,names)
        origin='RECONSTRUCTED_NORMAL_V6'
    else:
        u=swat_normal(n,names)
        origin='ABL d2_no_gate validation raw_disagreement -> frozen 15 targets -> [33:]'
        v=n['R'][b];tau=f['thresholds']['R_raw']['value']
        eq(np.quantile(v,.99,method='linear'),tau,'REF raw q99')
        ks=js(K/'normal_freeze.json')['datasets'][d]['raw']
        eq(tau,ks['threshold'],'REF B');eq((v>tau).sum(),ks['above'],'REF counts')
        state={'R_raw':info(v,tau)}
    par={k:parameters(r,y,t,a) for k,y in u.items()}
    arr=dict(target=t,groups=g,columns=np.array(cols),targets=np.array(names),**par)
    if d=='hai':
        with np.load(L/'normal.npz',allow_pickle=False) as old:
            for k,v in par.items():eq(v,old[k],'HAI original A stats '+k)
        # Historical normal A and B replay, no new variants.
        jm=P.stage_inputs(r,pred,t,g,par,('S3_conditional',))['S3_conditional']
        log('HAI normal check begins')
    for method in ['stage_REC','S3_conditional','S3_constant']+(['S2_constant'] if d=='hai' else []):
        key=method[:2]
        j=J_for(method,r,u.get(key),t,g,par.get(key))
        if d=='hai' and method=='S3_conditional':eq(j,jm,'r/u kernel versus prototype on all HAI normal J')
        ref,s,tau=freeze(a,b,j)
        eq(measure(ref,j[b],tau)[0],s,'B replay')
        if method=='stage_REC':
            eq(ref,n['ref_R_real'],'F R real local references')
            entry=f['thresholds']['R_real']
            eq(tau,entry['value'],'R_real q99');arraycheck(s,entry['B'],'R_real score B')
            eq((s>tau).sum(),entry['exceeded'],'R_real B alarms')
            if d=='swat':eq((s>tau).sum(),470,'SWaT 470')
        arr['ref_'+method]=ref
        state[method]=info(s,tau)
    if d=='hai':
        freeze0=js(L/'normal_freeze.json')
        req(sha(L/'normal.npz')==freeze0['normal_file'],'L normal file')
        tau0=js(L/'thresholds.json')
        for name,h in freeze0['thresholds'].items():
            t0=h['q99'];num=int(round(h['B_alarm_rate']*len(b)))
            eq(t0,tau0[name],'L q99')
            eq(num/len(b),h['B_alarm_rate'],'L integer B')
            if name in state:
                with np.load(L/'normal.npz') as old:eq(arr['ref_'+name],old['ref_'+name],'L A ref '+name)
                eq([state[name]['tau'],state[name]['B_alarms']],[t0,num],'L matched B')
            else:state[name]=dict(tau=t0,B_n=len(b),B_alarms=num,B_rate=h['B_alarm_rate'],B_source='L normal_freeze exact rate × B_n, verified as integer')
        for m in rules['L_rows']:eq(tau0[m],state[m]['tau'],m+' L historical threshold')
    result=dict(nature=tag,dataset=d,source=origin,normal_rows=len(r),A=len(a),B=len(b),A_keys_sha256=arrsha(n['key'][a]),B_keys_sha256=arrsha(n['key'][b]),columns=cols,targets=names,target_indices=t.tolist(),groups=g.tolist(),parameters={key:dict(mx=v[0].tolist(),mu=v[1].tolist(),b=v[2].tolist()) for key,v in par.items()},A_reference_sha256={k:arrsha(v) for k,v in arr.items() if k.startswith('ref_')},raw_input_sha256={k:arrsha(v) for k,v in u.items()},method=state,normal_only=True,kernel_check='exact HAI J against P, A sorted refs and B matches L' if d=='hai' else 'ABL all 98970 per-target, stage_D and 98937 F aligned exact')
    log(d,'B',[(x,h['B_alarms'],h['tau']) for x,h in state.items()])
    npz(d+'_normal.npz',**arr)
    result['file']=statfile(C/(d+'_normal.npz'))
    save(U/f'logs/{d}_normal.json',result)
def lock():
    verify_manifest()
    selected={d:js(U/f'logs/{d}_normal.json') for d in ('hai','swat') if (U/f'logs/{d}_normal.json').exists()}
    req(selected,'nothing ready')
    save(U/'normal_freeze.json',dict(nature=tag,utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),protocol_sha=sha(U/'protocol.json'),input_manifest=sha(U/'input_manifest.json'),code={p.name:sha(p) for p in sorted((U/'src').glob('*.py'))},datasets=selected))
    save(U/'logs/lock.json',statfile(U/'normal_freeze.json'))
    log('normal lock',sha(U/'normal_freeze.json'))
if __name__=='__main__':runner(lambda:lock() if sys.argv[1]=='lock' else normal(sys.argv[1]))
