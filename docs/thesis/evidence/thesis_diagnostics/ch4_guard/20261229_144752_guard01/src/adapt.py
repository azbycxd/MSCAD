"""Adapt only frozen, unlabelled arrays; order and precision locked to CONSTANT and SHIFT."""
from gbase import *
def export(ds,role,key,r,d3,mp):
    names,targets,t,group,mu=mp
    root=R/ds
    a=dict(dataset=np.array(ds),role=np.array(role),names=np.array(names),target=t,group=group,r=np.ascontiguousarray(r,dtype='f8'),d3=np.ascontiguousarray(d3,dtype='f8'))
    for k,v in zip(run.KEYS,key):a[k]=v.astype(np.int64)
    run.save(root/(role+'.npz'),**a)
    b=run.data(root/(role+'.npz'),ds,role)
    for k,v in a.items():eq(b[k],v,k)
    assert all(len(np.unique(b[k]))==len(r) for k in ['sec'])
    assert len(np.unique(np.column_stack([b['seg'],b['row']]),axis=0))==len(r)
    eq(b['names'][t],targets,'frozen target lookup')
    if role=='A':eq(b['d3'].mean(0,dtype=np.float64),mu['S3'],'A mean')
    agg=g.aggregate(run.prepare(b,mu['S3']),t,group)
    G=agg.shape[1]//2
    with np.load(H/ds/(role+'.npz'),allow_pickle=False) as v:
        for k in run.KEYS:eq(v[k],b[k],'SHIFT '+k)
        eq(v['groups'],np.unique(group),'groups')
        eq(agg[:,:G],v['R'],'old R')
        eq(agg[:,G:],v['D3'],'old D')
    rec={}
    for m,z in [('stage_REC',agg[:,:G]),('S3_constant',g.routes(agg)[:,G:])]:
        st=prior(ds)['method'][m]
        with np.load(ce.C/f'{ds}_normal.npz',allow_pickle=False) as ref:
            ref0=ref['ref_'+m]
            if role=='A':eq(np.sort(z,axis=0),ref0,'old A ref')
            else:
                s,flag=ce.measure(ref0,z,st['tau'])
                if role=='B':
                    eq(float(np.quantile(s,.99,method='linear')),st['tau'],'B tau')
                    assert st['B_score_sha256']==arrsha(s) and st['B_alarm_sha256']==arrsha(flag)
                else:
                    with np.load(ce.C/f'{ds}_scores.npz',allow_pickle=False) as old:
                        eq(s,old[m],'old pointwise score');eq(flag,old[m+'_alarm'],'old flag')
                rec[m]=dict(score=arrsha(s),flag=arrsha(flag),flag_n=int(flag.sum()),tau=st['tau'])
    seg=[]
    for i,j in g.segments(b['starts'],len(r)):
        n=int(j-i)
        seg.append(dict(id=int(b['seg'][i]),start=int(i),stop=int(j),first_row=int(b['row'][i]),last_row=int(b['row'][j-1]),
             first_second=int(b['sec'][i]),last_second=int(b['sec'][j-1]),n=n,blocks=n//g.W,edge_windows=max(n//g.W-4,0),tail=n%g.W))
    return dict(n=len(r),shape=[len(names),len(t),G],segments=seg,aggregate_exact=True,historical=rec,
        keys_unique=True,keys_sha=arrsha(np.column_stack(key)),raw_disagreement=arrsha(b['d3']),r_sha=arrsha(b['r']))
def normal_one(ds):
    p=R/ds;p.mkdir()
    mp=hb.mapping(ds);names,targets,t,gp,mu=mp
    with np.load(ce.normpath(ds),allow_pickle=False) as f:
        n={k:f[k] for k in (['r','key','a','b','time','raw_D']+(['z','D'] if ds=='swat' else []))}
    info=ce.prior(ds)
    for k,v in n.items():ce.arraycheck(v,info['cache'][k],k)
    cn.layout(ds,info,n)
    d3=n['raw_D'] if ds=='hai' else cn.swat_normal(n,targets)['S3']
    assert arrsha(d3)==prior(ds)['raw_input_sha256']['S3']
    eq(d3,n['raw_D'],'raw normal')
    rec=dict(names=names,targets=targets,target=t,group=gp,raw_sha=arrsha(d3))
    for role in ['A','B']:
        i=n[role.lower()]
        rec[role]=export(ds,role,[n['key'][i,0],n['key'][i,1],n['time'][i]],n['r'][i],d3[i],mp)
    invoke(ds,'freeze')
    st=npz(p/'states/state.npz')
    eq(st['mu'],mu['S3'],'C mu')
    rec.update(mu=st['mu'],B={},params={})
    for prefix in ('px','ps'):
        rec['params'][prefix]={k:st[prefix+'_'+k] for k in ('c','upper','edge')}
    for m in g.ROWS:
        rec['B'][m]={k:st[m+'_'+k].item() for k in ['tau','b_gt','b_eq','n_b','saturated']}
        rec['B'][m]['ref_sha256']=arrsha(st[m+'_ref'])
        rec['B'][m]['cuts']=[float(x) if np.isfinite(x) else 'inf' for x in st[m+'_cuts']]
        assert st[m+'_ref'].shape==(rec['A']['n'],len(np.unique(gp))*(1 if m=='REC' else 2))
    return rec
def freeze():
    ensure();gitcheck()
    meta={ds:normal_one(ds) for ds in dslist}
    pins=files([R/ds/k for ds in dslist for k in ['A.npz','B.npz','states/state.npz']]+[R/'protocol.json'])
    dump('normal_freeze.json',dict(at=now(),datasets=meta,files=pins,label_access=False))
    dump('logs/normal_lock.json',statfile(R/'normal_freeze.json'))
    print('locked',sha(R/'normal_freeze.json'))
def test_one(ds):
    mp=hb.mapping(ds);names,targets,t,gp,mu=mp
    vinfo=read(ce.V/f'shared_source_{ds}.json')
    assert vinfo['status']=='PASS' and vinfo['target_order']==targets and sha(ce.uni(ds))==vinfo['prediction_archive_sha256']
    with np.load(ce.testpath(ds),allow_pickle=False) as f,np.load(ce.uni(ds),allow_pickle=False) as v,np.load(ce.C/f'{ds}_scores.npz',allow_pickle=False) as old:
        kk={k:f[k] for k in ['file','idx','time']}
        idx,counts=ce.binding(ds,kk,v)
        eq(idx,old['endpoint'],'C kept keys')
        for k,vv in kk.items():eq(vv[idx],old[k],'C '+k)
        assert len(np.unique(kk['time']))==len(kk['time'])
        eq(counts,read(h.C/f'logs/{ds}_scores.json')['full_segment_lengths'],'full segments')
        j=ce.mapping(ce.P.names(v['target_order']),ce.P.names(v['primary_target_order']),targets)
        u=v['S3_formal_raw']
        eq(u,f['raw_D'],'F/V')
        cross=v['pred_cross'][:,j].astype('f8',copy=False)
        diff=np.abs(v['pred_self'][:,j].astype('f8',copy=False)-cross)
        near(diff,u,'v6 S3 raw',1e-9)
        mx=float(np.max(np.abs(diff-u)))
        raw=(diff if ds=='hai' else u)[idx]
        del diff,cross,u
        rec=export(ds,'T',[a[idx] for a in kk.values()],f['r'][idx],raw,mp)
    rec.update(raw_v6_max_diff=mx,full_lengths=counts,removed=int(sum(counts)-len(idx)),keys_kept=arrsha(idx))
    return rec
def score():
    frozen();gitcheck()
    meta={ds:test_one(ds) for ds in dslist}
    dump('test_binding.json',dict(at=now(),datasets=meta,label_access=False))
    for ds in dslist:invoke(ds,'score')
    paths=[R/ds/'T.npz' for ds in dslist]+[p for ds in dslist for p in (R/ds/'pred').glob('*.npz')]+[R/'test_binding.json']
    dump('scores_lock.json',dict(at=now(),files=files(paths),normal=sha(R/'normal_freeze.json'),label_access=False))
    print('test sealed',sha(R/'scores_lock.json'))
if __name__=='__main__':action({'freeze':freeze,'score':score}[sys.argv[1]])
