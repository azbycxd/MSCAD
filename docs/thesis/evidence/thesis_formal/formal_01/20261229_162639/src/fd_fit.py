"""Formal gate with the industrial A1 helper and original centered ridge solver. No data-loader entry points."""
from fd_data import *
import ast,types,sklearn,gc
from sklearn.preprocessing import StandardScaler
from data.transforms import StandardScaler as SWScaler
from dataclasses import dataclass
HD=P/'scripts/thesis/02_collaboration'
WPATH=HD/'run_wadi_b1_external.py'; APATH=P/'scripts/thesis/03_ablation/run_innovation2_a1.py'
def extract(path, names, space):
    tree=ast.parse(path.read_text(encoding='utf-8-sig'))
    defs=[x for x in tree.body if isinstance(x,(ast.FunctionDef,ast.ClassDef)) and x.name in names]
    assert set(x.name for x in defs)==set(names)
    mod=types.ModuleType('fd_'+path.stem);sys.modules[mod.__name__]=mod
    mod.__dict__.update(np=np,pd=pd,dataclass=dataclass,MAX_LAG=30,ALPHA=1.,**space)
    exec(compile(ast.Module(body=defs,type_ignores=[]),str(path),'exec'),mod.__dict__)
    return mod
W=extract(WPATH,'LinearModel SufficientStats design fit_stats model_from_stats fit_ridge leave_target_out_models'.split(),{})
A1=extract(APATH,'robust skill split_halves evaluate_views fit_industrial'.split(),dict(W=W))
lags={'full':((1,5,10,20,30),(0,1,5,10,20,30)),'short':((1,),(0,1))}
def roles(ds,role):
    path=raw(ds,role)
    assert sha(path)==js(M/f'fd_{ds}_binding.json')['raw'][role]
    return load(path)
def slices(v):
    n=len(v['seg']);edges=np.r_[0,np.flatnonzero(np.diff(v['seg']))+1,n]
    for i,(lo,hi) in enumerate(zip(edges,edges[1:]),1):
        assert np.all(v['seg'][lo:hi]==i) and all(np.all(np.diff(v[k][lo:hi])==1) for k in ('row','sec'))
        yield slice(lo,hi)
def transform(ds,x,mean,scale):
    return ((x.astype('f4' if ds=='swat' else 'f8',copy=False)-mean)/scale).astype('f8',copy=False)
def normal_specs(ds):
    tr=roles(ds,'train');spl=list(slices(tr))
    if ds=='hai':
        scaler=StandardScaler()
        for s in spl:scaler.partial_fit(np.asfortranarray(tr['x'][s]))
        mean,scale=scaler.mean_.copy(),scaler.scale_.copy()
    else:
        scaler=SWScaler().fit(np.ascontiguousarray(tr['x'],dtype='f4'))
        mean,scale=scaler.mean_.ravel().copy(),scaler.effective_scale_.ravel().copy()
    assert (scale>0).all()
    def trans(x):
        v=transform(ds,x,mean,scale)
        assert np.array_equal(v,scaler.transform(x.astype(mean.dtype)))
        return v
    train=[trans(tr['x'][s]) for s in spl]
    group,names=tr['group'],tr['names'];del tr
    a,b=[roles(ds,k) for k in ['A','B']]
    V=[]
    for i,j in zip(slices(a),slices(b)):
        for k in ['row','sec']:assert a[k][i][-1]+1==b[k][j][0]
        V.append(trans(np.vstack((a['x'][i],b['x'][j]))))
    return train,V,dict(mean=mean,scale=scale,names=names,group=group)
def gates(ds):
    srcs=[Path(__file__),R/'src/fd_data.py',WPATH,APATH,P/'data/transforms.py',HD/'run_swat2015_final_unified.py',HD/'run_hai21_final_unified.py',Path(fc.__file__),R/'protocol.json',D/f'fd_{ds}_train_schema.csv',M/f'fd_{ds}_normal.json',M/f'fd_{ds}_binding.json']
    historical=O/('thesis_hai21_final_unified' if ds=='hai' else 'thesis_swat_final_unified')/'dual_targets_unified_frozen.csv'
    srcs.append(historical)
    pins={rel(path):sha(path) for path in srcs}
    assert pins[rel(D/f'fd_{ds}_train_schema.csv')]==js(M/f'fd_{ds}_normal.json')['schema']
    dump(M/f'fd_{ds}_gate_plan.json',dict(at=now(),pins=pins,solver='A1.fit_industrial with W.leave_target_out_models and W.fit_ridge, stride 1, float64 centered intercept, alpha=1',lags=lags,starts={'full':30,'short':30},gate='per-file Train: 80/20, full V and independent V halves, all eight strictly positive plus median ratio <=2 and q95 ratio<=3',numpy=np.__version__,sklearn=sklearn.__version__,test_access=False))
    schema=csvrows(D/f'fd_{ds}_train_schema.csv')
    train,V,mapping=normal_specs(ds)
    names=mapping['names'];group=mapping['group']
    assert [r['channel'] for r in schema]==list(names)
    fit=[x[:4*len(x)//5] for x in train];select=[x[4*len(x)//5:] for x in train]
    groups=[]
    for g in np.unique(group):
        us=[i for i,r in enumerate(schema) if r['nonconstant']=='True' and group[i]==g]
        ts=[i for i in us if schema[i]['variable_kind']=='continuous' and len(us)>1]
        groups.append(dict(label='P'+str(g),usable_indices=us,usable_names=names[us].tolist(),target_indices=ts,target_names=names[ts].tolist()))
    old={v['target'] for v in csvrows(historical)}
    diff=[dict(r,legacy_full=r['channel'] in old) for r in schema]
    out={}
    for leg,(sl,cl) in lags.items():
        di=[];fitted={}
        for grp in groups:
            if not grp['target_indices']:continue
            stats,models=A1.fit_industrial([grp],fit,select,train,V,sl,cl)
            di.extend(stats.to_dict('records'));fitted.update(models)
            print(ds,leg,grp['label'],len(stats),sum(stats.stage_D),flush=True)
        keep=[r['target'] for r in di if r['stage_D']]
        skill=[r['target'] for r in di if r['stage_C']]
        target=np.asarray([r['target_index'] for r in di],dtype='i8')
        full=np.asarray([r['stage_D'] for r in di],bool);eight=np.asarray([r['stage_C'] for r in di],bool)
        nmax=max(len(m['source_indices']) for m in fitted.values())
        cross_sources=np.full((len(di),nmax),-1,dtype='i8')
        cross_w=np.zeros((len(di),nmax*len(cl)),dtype='f8')
        self_w=np.zeros((len(di),len(sl)),dtype='f8');self_b=np.zeros(len(di));cross_b=np.zeros(len(di))
        for j,row in enumerate(di):
            m=fitted[row['target']];ti=target[j];sources=m['source_indices'];n=len(sources)
            assert ti not in sources and np.all(group[sources]==group[ti])
            assert sources==[k for k,r in enumerate(schema) if group[k]==group[ti] and r['nonconstant']=='True' and k!=ti]
            cross_sources[j,:n]=sources
            cross_w[j,:n*len(cl)]=m['cross_model'].coef[:,0];self_w[j]=m['self_model'].coef[:,0]
            self_b[j]=m['self_model'].intercept[0];cross_b[j]=m['cross_model'].intercept[0]
            checks=[k for k in row if k.endswith('_skill')]
            assert len(checks)==8
            no=[k for k in checks if not row[k]>0]
            assert (not no)==eight[j]
            if not row['median_ratio']<=2:no.append('median_ratio')
            if not row['q95_ratio']<=3:no.append('q95_ratio')
            assert (not no)==full[j]
            row.update(dataset=ds,lags=leg,source_names=';'.join(m['source_names']),source_indices=';'.join(map(str,sources)),reason=';'.join(no) or 'retained')
        index={x['target']:x for x in di}
        for row in diff:
            t=row['channel'];z=index.get(t,{})
            reason='constant' if row['nonconstant']=='False' else 'noncontinuous' if row['variable_kind']!='continuous' else 'no_source'
            row[leg+'_candidate']=bool(z);row[leg+'_skill']=z.get('stage_C',False);row[leg+'_retained']=z.get('stage_D',False);row[leg+'_reason']=z.get('reason',reason)
            if leg=='full':row['change_vs_legacy']='added' if t in keep and t not in old else 'removed' if t in old and t not in keep else 'same'
        assert all(np.isfinite(z).all() for z in [self_w,self_b,cross_w,cross_b])
        path=C/f'fd_{ds}_{leg}_coef.npz'
        npz(path,**mapping,target=target,full=full,eight=eight,self_lag=sl,cross_lag=cl,self_w=self_w,self_b=self_b,cross_w=cross_w,cross_b=cross_b,cross_sources=cross_sources)
        tabl=D/f'fd_{ds}_{leg}_gate.csv';table(tabl,di)
        out[leg]=dict(candidates=names[target],skill=skill,retained=keep,coef_sha256=sha(path),table_sha256=sha(tabl),added=sorted(set(keep)-old),removed=sorted(old-set(keep)),target_by_stage={g['label']:[q for q in keep if q in g['target_names']] for g in groups})
        print(ds,leg,len(di),len(skill),len(keep),out[leg]['added'],out[leg]['removed'],flush=True)
    table(D/f'fd_{ds}_target_diff.csv',diff)
    assert all(sha(P/k)==v for k,v in pins.items())
    dump(M/f'fd_{ds}_gate_lock.json',dict(at=now(),source=sha(M/f'fd_{ds}_gate_plan.json'),test_access=False,gate=out,fit_rows=[len(x) for x in fit],select_rows=[len(x) for x in select],train_rows=[len(x) for x in train],validation_rows=[len(x) for x in V],scaler='sklearn partial_fit(file Train prefix, f64)' if ds=='hai' else 'data.transforms.StandardScaler.fit(Train f32), standardized f32 cast to f64'))
if __name__=='__main__':
    for ds in sys.argv[1:]:
        try:
            if ds=='merge':table(D/'target_diff.csv',[v for d in ['hai','swat'] for v in csvrows(D/f'fd_{d}_target_diff.csv')])
            else:gates(ds)
        except Exception:
            dump(R/'logs'/f'fd_fit_error_{time.time_ns()}.json',dict(trace=traceback.format_exc()))
            traceback.print_exc()
