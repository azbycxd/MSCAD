"""Build unlabelled matrices. No test access in freeze, no calibration in score."""
from bridge import *
def mapping(d):
    cols,names,t,g=ce.dmap(d)
    v=prior(d)
    with np.load(ce.C/f'{d}_normal.npz',allow_pickle=False) as q:
        for a,b,k in [('target','target_indices',t),('groups','groups',g),('columns','columns',cols),('targets','targets',names)]:
            eq(q[a],k,a);eq(v[b],k,b)
        mu={z:q[z][1] for z in (['S3','S2'] if d=='hai' else ['S3'])}
        for k,x in mu.items():eq(x,v['parameters'][k]['mu'],k)
    return cols,names,t,g,mu
def qnormal(n,names):
    # Same Q alignment as normal.hai_normal, excluding unrelated old fusion paths.
    q=rd(ce.Q/'normal_freeze.json')
    assert q['source_level']=='RECONSTRUCTED_NORMAL_V6' and q['target_order']==names
    out={k:np.empty((len(n['r']),len(names)),float) for k in ('S3','S2')}
    cur=0
    for i,part in enumerate(q['segments']):
        p=f'normal/train{i+1}_validation_predictions.npz'
        assert sha(ce.Q/p)==q['predictions'][p]['sha256']
        with np.load(ce.Q/p,allow_pickle=False) as a:
            eq(a['target_order'],names,'Q targets')
            eq(a['source_file'].item(),part['file'],'Q source')
            raw=np.arange(part['validation_start']+30,part['end_exclusive'])
            eq(raw,a['raw_index'],'Q row')
            v=a['valid'].astype(bool);eq(v,raw>=part['validation_start']+63,'Q valid')
            m=int(v.sum());sl=slice(cur,cur+m)
            eq(np.column_stack([a['file_code'][v],raw[v]]),n['key'][sl],'Q keys')
            eq(a['timestamp'][v],n['time'][sl],'Q time')
            eq(a['is_A'][v],np.arange(m)<m//2,'Q A');eq(a['is_B'][v],np.arange(m)>=m//2,'Q B')
            c=a['pred_cross'][v].astype(float)
            for z,b in [('S3','pred_self'),('S2','z')]:out[z][sl]=np.abs(a[b][v].astype(float)-c)
            cur+=m
    assert cur==184134
    near(out['S3'],n['raw_D'],'HAI normal F disagreement',1e-9)
    return out
def components(r,u,t,g,mu):
    res={}
    for name,raw in u.items():
        x=alg.stage_pair(r,raw,mu[name],t,g)
        if 'R' in res:eq(x[:,:,0],res['R'],'REC unchanged')
        else:
            res['R']=x[:,:,0].copy()
            eq(res['R'],ce.J_for('stage_REC',r,None,t,g,None),'C R exact')
        D=x[:,:,1].copy()
        if name=='S3':
            with np.load(ce.C/('hai_normal.npz' if len(t)==54 else 'swat_normal.npz')) as st:
                eq(res['R']+D,ce.J_for('S3_constant',r,raw,t,g,st[name]),'C J exact')
        for i,grp in enumerate(np.unique(g)):
            if not np.any(g[t]==grp):assert not np.any(D[:,i])
        res['D'+name[1]]=D
    return res
def write(d,role,keys,g,mat,index):
    file=R/d/(role+'.npz')
    payload=dict(dataset=d,role=role,seg=keys[0][index].astype('i8'),row=keys[1][index].astype('i8'),sec=keys[2][index].astype('i8'),groups=np.unique(g))
    for k,v in mat.items():payload[k]=v[index]
    app.save_npz(file,**payload)
    a=app.load_input(file,d,role)
    for k,v in payload.items():eq(a[k],v,k)
    return a
def frozen(d):
    root=R/d;root.mkdir()
    cols,names,t,g,mu=mapping(d)
    with np.load(ce.normpath(d),allow_pickle=False) as fi:
        n={k:fi[k] for k in ['r','key','time','a','b','raw_D','z','D']}
    f=ce.prior(d)
    for k,v in n.items():ce.arraycheck(v,f['cache'][k],k)
    cn.layout(d,f,n)
    u=qnormal(n,names) if d=='hai' else cn.swat_normal(n,names)
    st=prior(d)
    for k,v in u.items():
        eq(arrsha(v),st['raw_input_sha256'][k],'raw A+B')
        eq(alg.mean_A(v[n['a']]),mu[k],'normal mean A')
    x=components(n['r'],u,t,g,mu)
    keys=[n['key'][:,0],n['key'][:,1],n['time']]
    a,b=[write(d,k,keys,g,x,n[k.lower()]) for k in ('A','B')]
    for name,z in [('A',a),('B',b)]:
        assert arrsha(n['key'][n[name.lower()]])==st[name+'_keys_sha256']
        assert z['starts'][0] and len(runs(z))==(3 if d=='hai' else 1)
    records={}
    app.write_normal(d,root/'A.npz',root/'B.npz',root/'frozen',methods(d))
    for name in methods(d):
        state=app.read_state(root/'frozen',name,a['groups'],d)
        kind,mode=app.ROWS[name]
        jb=alg.replay(app.pair(b,kind),b['starts'],state.bg,mode)
        s=alg.evidence(state.ref,jb)
        eq(state.tau,np.quantile(s,.99,method='linear'),'B q99')
        eq(np.any(jb>state.cuts,axis=1),s>state.tau,'strict B')
        for l,h in runs(b):eq(jb[l:min(h,l+64)],app.pair(b,kind)[l:min(h,l+64)].sum(axis=2),'B reset')
        if name in static:
            with np.load(ce.C/f'{d}_normal.npz') as q:eq(q['ref_'+name],state.ref,'A static ref')
            old=st['method'][name]
            eq((state.tau,state.b_alarms),(old['tau'],old['B_alarms']),'static B threshold/count')
            assert arrsha(s)==old['B_score_sha256'] and arrsha(s>state.tau)==old['B_alarm_sha256']
            if d=='swat':
                eq([state.b_alarms,state.b_equal],[470,67] if name=='stage_REC' else [159,406],'SWaT ties')
        records[name]=dict(method=name,kind=kind,mode=mode,tau=state.tau,raw_cuts=state.cuts,center=state.bg.center,limit=state.bg.limit,
            zero_limit=[f'P{a["groups"][j]}.'+('R' if i==0 else kind) for j,i in np.argwhere(state.bg.limit==0)],
            ref_sha=arrsha(state.ref),B_n=len(s),B_gt=state.b_alarms,B_equal=state.b_equal,B_score_sha=arrsha(s),B_alarm_sha=arrsha(s>state.tau))
    return dict(source=st['source'],columns=cols,targets=names,indices=t,groups=g,group_order=a['groups'],mu_A=mu,raw_sha256=st['raw_input_sha256'],A=stats(a),B=stats(b),methods=records,static_A_B_exact=True)
def freeze():
    assert rd(R/'input_manifest.json')['protocol']==sha(R/'protocol.json')
    gitcheck()
    data={d:frozen(d) for d in dslist}
    files=localfiles(['hai','swat','package','src'])
    for k in ['protocol.json','input_manifest.json','git_before.json','logs/unittest.txt','logs/sizes.txt']:files[k]=sha(R/k)
    dump(R/'normal_freeze.json',dict(datasets=data,locked=now(),pins=files,label_access=False))
    dump(R/'logs/normal_lock.json',statfile(R/'normal_freeze.json'))
    print('frozen',sha(R/'normal_freeze.json'))
def testinput(d):
    root=R/d;cols,names,t,g,mu=mapping(d)
    vinfo=rd(ce.V/f'shared_source_{d}.json')
    assert vinfo['status']=='PASS' and vinfo['target_order']==names and vinfo['prediction_archive_sha256']==sha(ce.uni(d))
    with np.load(ce.testpath(d),allow_pickle=False) as f,np.load(ce.uni(d),allow_pickle=False) as v,np.load(ce.C/f'{d}_scores.npz') as old:
        keys={k:f[k] for k in ('file','idx','time')}
        keep,counts=ce.binding(d,keys,v)
        eq(keep,old['endpoint'],'C retained keys')
        for k in keys:eq(keys[k][keep],old[k],'C '+k)
        j=ce.mapping(ce.P.names(v['target_order']),ce.P.names(v['primary_target_order']),names)
        assert len(v['target_order'])==(56 if d=='hai' else 25)
        formal=v['S3_formal_raw']
        eq(formal,f['raw_D'],'F raw test')
        sc=v['pred_cross'][:,j].astype(float,copy=False)
        u3=np.abs(v['pred_self'][:,j].astype(float,copy=False)-sc)
        near(formal,u3,'shared formal',1e-9)
        diff=float(np.abs(formal-u3).max())
        raw={'S3':u3[keep] if d=='hai' else formal}
        if d=='hai':raw['S2']=np.abs(v['z'][:,j].astype(float,copy=False)-sc)[keep]
        r=f['r'][keep]
        assert r.shape==(len(keep),len(cols))
        del u3,formal,sc
    x=components(r,raw,t,g,mu)
    inp=write(d,'T',[keys[k][keep] for k in ('file','idx','time')],g,x,slice(None))
    meta=stats(inp)
    assert meta['n']==ce.counts[d][1]
    receipt=rd(C/f'logs/{d}_scores.json')
    eq(counts,receipt['full_segment_lengths'],'segments')
    with np.load(ce.C/f'{d}_scores.npz') as old:
        for name in static:
            state=app.read_state(root/'frozen',name,inp['groups'],d)
            J=x['R'] if name=='stage_REC' else x['R']+x['D3']
            s,flag=ce.measure(state.ref,J,state.tau)
            eq(s,old[name],'C static point score');eq(flag,old[name+'_alarm'],'C point alarm')
            assert arrsha(s)==receipt['score_hash'][name] and arrsha(flag)==receipt['alarm_hash'][name]
    return dict(T=meta,raw_max_abs=diff,full_lengths=counts,retained_idx_sha=arrsha(keep),removed=int(sum(counts)-len(keep)),C_static_exact=True)
def score():
    load_lock();gitcheck()
    details={d:testinput(d) for d in dslist}
    dump(R/'logs/T_inputs.json',dict(datasets=details,normal_sha=sha(R/'normal_freeze.json'),at=now(),label_access=False))
    for d in dslist:
        root=R/d
        app.write_scores(d,root/'T.npz',root/'frozen',root/'scores',methods(d))
    h=localfiles([d+'/scores' for d in dslist])
    for d in dslist:h[d+'/T.npz']=sha(R/d/'T.npz')
    dump(R/'logs/scores_lock.json',dict(at=now(),normal_sha=sha(R/'normal_freeze.json'),T_meta=sha(R/'logs/T_inputs.json'),files=h,label_access=False))
if __name__=='__main__':invoke({'freeze':freeze,'score':score}[sys.argv[1]])
