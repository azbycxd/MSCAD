"""Unlabelled pointwise scoring. Read no label or event array."""
from kernel import *
# Preserve the endpoint column named "file" via NPY members. numpy.savez reserves file.
def save_unlabelled(path,**arr):
    with zipfile.ZipFile(C/path,'x',compression=zipfile.ZIP_STORED) as stream:
        for name,val in arr.items():
            with stream.open(name+'.npy','w',force_zip64=True) as h:
                np.save(h,np.asarray(val),allow_pickle=False)
def locked(d):
    verify_manifest()
    req(statfile(U/'normal_freeze.json')==js(U/'logs/lock.json'),'normal freeze')
    fr=js(U/'normal_freeze.json')
    req(fr['input_manifest']==sha(U/'input_manifest.json') and fr['protocol_sha']==sha(U/'protocol.json'),'lock chain')
    for name,h in fr['code'].items():req(sha(U/'src'/name)==h,name)
    st=fr['datasets'][d]
    req(statfile(C/(d+'_normal.npz'))==st['file'],'parameters')
    return st
def binding(d,keys,v):
    f,i,ts=map(keys.get,['file','idx','time'])
    N=401690 if d=='hai' else 449793
    eq(f.shape,(N,),'full timeline')
    eq(v['local_index'],i,'V local index');eq(v['timestamp'],ts,'V time')
    for a in ('valid_endpoint','valid_mask'):eq(v[a],np.ones(N,bool),a)
    fi=v['file_id'];eq(fi,v['segment_id'],'file == segment')
    gi=v['global_index']
    if d=='swat':
        seg=js(T25)['test_segments'];eq([s['row_count'] for s in seg],[298837,151082],'T25')
        eq(f,fi.astype(int)+1,'V 0/1 to F 1/2')
    else:
        # CH4-REF-01 original file order on all 401,690 rows, then PURGED64.
        eq(fi,np.array(['']+['test%d.csv.gz'%k for k in range(1,6)])[f.astype(int)],'HAI filenames')
    counts=[]
    cursor=0;end=0
    for j in range(5 if d=='hai' else 2):
        loc=np.flatnonzero(f==j+1);count=len(loc)+63
        eq(loc,np.arange(end,end+len(loc)),'one continuous file')
        eq(i[loc],np.arange(63,count),'file-local endpoint')
        eq(gi[loc],cursor+i[loc],'global index')
        eq(np.diff(ts[loc]),np.ones(len(loc)-1),'time step')
        if d=='swat':
            item=seg[j];eq(count,item['row_count'],'length')
            start=int(np.datetime64(item['start'],'s').astype('i8'))
            eq(ts[loc],start+i[loc],'T25 raw timestamps')
            eq(ts[loc[-1]],int(np.datetime64(item['end_inclusive'],'s').astype('i8')),'T25 end')
        end+=len(loc);cursor+=count;counts.append(len(loc))
    req(end==N,'segments')
    if d=='hai':
        with np.load(K/'cache/hai_masks.npz',allow_pickle=False) as ma:
            for k in ('file','idx','time'):eq(keys[k],ma[k],'K '+k)
            keep=ma['PURGED64'].astype(bool)
        eq(keep.sum(),358488,'purge')
    else:keep=np.ones(N,bool)
    return np.flatnonzero(keep),counts
def swat_ties():
    st=locked('swat')
    with np.load(C/'swat_normal.npz') as q,np.load(normpath('swat')) as n,np.load(NY) as z:
        b=n['b'];ix=P.idx_lookup(P.names(z['candidate_names']),st['targets'])
        u=np.ascontiguousarray(z['raw_disagreement'][33:,ix],dtype=np.float64)[b]
        r=n['r'][b];rows0=[]
        for m in ['stage_REC','S3_constant','S3_conditional','R_raw']:
            if m=='R_raw':s=n['R'][b]
            else:
                j=J_for(m,r,u,q['target'],q['groups'],q['S3'])
                s=P.score(q['ref_'+m],j)
            meta=st['method'][m];tau=meta['tau']
            eq(meta['B_score_sha256'],arrsha(s),m+' B ties')
            rows0.append(dict(method=m,n=len(s),lower=int((s<tau).sum()),equal=int((s==tau).sum()),above=int((s>tau).sum()),q99=tau))
    table('swat_B_ties.csv',rows0)
    log(rows0)
def unlabelled(d):
    h=locked(d)
    test=js(U/'logs/tests.json')
    if d=='swat':
        hp=U/'logs/hai_scores.json'
        if hp.exists():req(js(hp)['S3_conditional_replay_exact'],'HAI replay')
        else:req(test['passed'] and 'test_random_agreement_with_prototype' in test['detail'],'independent fallback')
    col,targets,t,g=dmap(d)
    eq(h['targets'],targets,'frozen order')
    vinfo=js(V/f'shared_source_{d}.json')
    req(vinfo['status']=='PASS' and sha(uni(d))==vinfo['prediction_archive_sha256'] and vinfo['target_order']==targets,'v6 source')
    with np.load(testpath(d),allow_pickle=False) as f,np.load(uni(d),allow_pickle=False) as v:
        keys={x:f[x] for x in ['file','idx','time']}
        idx,counts=binding(d,keys,v)
        j=mapping(P.names(v['target_order']),P.names(v['primary_target_order']),targets)
        eq(len(v['target_order']),56 if d=='hai' else 25,'candidate count')
        a=np.asarray(v['pred_self'][:,j],np.float64);c=np.asarray(v['pred_cross'][:,j],np.float64)
        formal=v['S3_formal_raw']
        eq(formal.shape,(len(keys['idx']),len(t)),'formal shape')
        mx=0.
        for pos in range(0,len(a),8192):
            sl=slice(pos,pos+8192)
            raw=np.abs(a[sl]-c[sl]);mx=max(mx,float(np.abs(raw-formal[sl]).max()))
            near(raw,formal[sl],'full formal S3',1e-9)
        eq(formal,f['raw_D'],'F raw match')
        z0=calibrated(formal,loadrefs(d,targets));eq(z0,f['z'],'V/F standardized')
        eq(z0.max(1),v['S3_formal'],'formal S3 max');eq(v['S3_formal'],f['D'],'F system')
        del z0
        if d=='hai':
            u2=abs(np.asarray(v['z'][:,j],np.float64)-c)[idx]
            u3=abs(a[idx]-c[idx])
        else:
            # Already in formal 15-column order. No observation or artificial triplet.
            u3=formal
        del a,c,formal
        r=f['r'][idx] if d=='hai' else f['r']
        req(r.shape==(len(idx),len(col)),'r support')
        if d=='swat':background=f['R']
    scores={};alarms={};state=h['method']
    methods=(rules['L_rows']+rules['new_HAI']) if d=='hai' else ['stage_REC','S3_constant','S3_conditional','R_raw']
    if d=='hai':
        with np.load(L/'scores.npz',allow_pickle=False) as s:
            eq(s['endpoint'],idx,'L PURGED64 endpoints')
            for name in rules['L_rows']:
                scores[name]=s[name];alarms[name]=scores[name]>state[name]['tau']
    else:
        scores['R_raw']=background
        alarms['R_raw']=background>state['R_raw']['tau']
    detail={}
    with np.load(C/(d+'_normal.npz'),allow_pickle=False) as q:
        eq(q['target'],t,'normal target order');eq(q['groups'],g,'normal group order')
        for name in (['S3_conditional','stage_REC','S2_constant','S3_constant'] if d=='hai' else methods[:-1]):
            u=u2 if name.startswith('S2') else u3
            pars=q[name[:2]] if name!='stage_REC' else None
            J=J_for(name,r,u,t,g,pars)
            ref=q['ref_'+name]
            s,flag=measure(ref,J,state[name]['tau'])
            if d=='swat' and name=='stage_REC':
                with np.load(F/'cache/swat_R_real_levels.npz') as arch:
                    eq(J,arch['local'],'F stage REC inputs')
                    eq(s,np.max(arch['e'],axis=1),'F cached stage score')
            if name in scores:
                eq(s,scores[name],name+' exact full-score replay')
                eq(flag,alarms[name],name+' point alarms')
                detail[name]=dict(points=len(s),max_abs_diff=0,alarm_disagreements=0)
            else:scores[name]=s;alarms[name]=flag
    req(set(scores)==set(methods) and all(np.isfinite(v).all() and len(v)==len(idx) for v in scores.values()),'coverage')
    out={k:v[idx] for k,v in keys.items()}
    for m in methods:out[m]=scores[m];out[m+'_alarm']=alarms[m]
    save_unlabelled(d+'_scores.npz',endpoint=idx,**out)
    with np.load(C/(d+'_scores.npz'),allow_pickle=False) as back:
        eq(back['endpoint'],idx,'score keys')
        for k,v in out.items():eq(back[k],v,'score readback '+k)
    save(U/f'logs/{d}_scores.json',dict(nature=tag,normal_sha=sha(U/'normal_freeze.json'),utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),test=statfile(C/(d+'_scores.npz')),methods=methods,full_segment_lengths=counts,n=len(idx),score_hash={k:arrsha(x) for k,x in scores.items()},alarm_hash={k:arrsha(x) for k,x in alarms.items()},formal_max_abs=mx,formal_tol=1e-9,compact_alarm_exact=True,constant_direct_exact=True,replays=detail,S3_conditional_replay_exact=d=='hai' and 'S3_conditional' in detail,label_access=False))
    log('unlabelled',d,len(idx),methods,detail,'max |v6-formal|',mx)
if __name__=='__main__':runner(lambda:swat_ties() if sys.argv[1]=='ties' else unlabelled(sys.argv[1]))
