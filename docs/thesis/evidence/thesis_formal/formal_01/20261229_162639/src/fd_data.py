"""FORMAL-01 data adapter. Only structural headers, timestamps and authorized process columns are parsed."""
from pathlib import Path
import sys,hashlib,json,csv,os,time,datetime,traceback
import numpy as np
import pandas as pd
R=Path(__file__).resolve().parents[1];P=R.parents[3];M=R/'manifests';C=R/'cache';D=R/'tables';O=P/'outputs'
assert __debug__ and P==Path.cwd() and R.parent.name=='formal_01'
sys.path[:0]=[str(P/'MSCAD_FORMAL_01'),str(P)]
import formal_core as fc
tag='RETROSPECTIVE_FIXED_PROTOCOL'
def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as fp:
        for b in iter(lambda:fp.read(4194304),b''):h.update(b)
    return h.hexdigest()
def arrsha(x):return hashlib.sha256(np.ascontiguousarray(x).view(np.uint8)).hexdigest()
def js(p):return json.loads(p.read_text(encoding='utf-8-sig'))
def csvrows(p):
    with p.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def dump(p,d):
    with p.open('x',encoding='utf8') as f:json.dump(dict(d,nature=tag),f,indent=2,ensure_ascii=False,allow_nan=False,default=lambda v:v.tolist())
def table(p,rows):
    with p.open('x',encoding='utf-8-sig',newline='') as f:
        out=csv.DictWriter(f,fieldnames=list(dict.fromkeys(['nature']+[k for v in rows for k in v])))
        out.writeheader()
        for row in rows:out.writerow(dict(row,nature=tag))
def npz(p,**kw):
    tmp=p.with_suffix('.partial')
    assert not p.exists()
    with tmp.open('xb') as f:np.savez(f,**kw)
    with np.load(tmp,allow_pickle=False) as a:
        for k,v in kw.items():assert np.array_equal(a[k],v),k
    tmp.rename(p)
def load(p):
    with np.load(p,allow_pickle=False) as f:return {k:f[k] for k in f.files}
def rel(p):return p.relative_to(P).as_posix()
def now():return datetime.datetime.now().astimezone().isoformat()
def stamp(t):return int(np.datetime64(t,'s').astype(int))
def keyhash(*arrays):return arrsha(np.column_stack(arrays))
def raw(ds,role):return C/f'{ds}_{role}_raw.npz'
def fd(ds):
    H=P/'dataset/hai/hai-21.03';A=O/'thesis_hai21_a0_audit';sw=O/'thesis_midterm_s1/cache';files={}
    if ds=='hai':
        records={q['file']:q for q in csvrows(A/'file_manifest.csv')}
        inputs=[H/n for n in records]+[A/n for n in ['variable_schema.csv','process_groups.csv','file_manifest.csv']]
        assert len(records)==8
    else:
        t25=O/'thesis_t25_swat2015_protocol/segment_manifest.json';schema=O/'thesis_t2_swat2015_audit/schema_profile.json'
        ref=O/'thesis_diagnostics/ch4_reference/20261229_010137_ref01/input_manifest.json'
        inputs=[sw/n for n in ['normal_v1_features.npy','attack_v0_features.npy','attack_v0_timestamps.npy','cache_manifest.json']]+[t25,schema,ref]+[P/'dataset/Swat_2015/Physical'/n for n in ['SWaT_Dataset_Normal_v1.xlsx','SWaT_Dataset_Attack_v0.xlsx']]
    inputs+=[Path(__file__),Path(fc.__file__),P/'MSCAD_FORMAL_01/MSCAD_FORMAL_01.md',P/'scripts/thesis/00_audit'/('audit_hai21_a0.py' if ds=='hai' else 'audit_swat2015_source.py')]
    for q in inputs:files[rel(q)]=sha(q)
    assert files[rel(Path(fc.__file__))]=='575ad532383b1458f7ae6af737a12d3bbefafc5ffc2578b5b82002c5309b6983'
    dump(M/f'fd_{ds}_source.json',dict(dataset=ds,at=now(),inputs=files,policy='No label column parsed. Exact row and seconds. Split before windows.'))
    parts=[];mismatch=[];dup=[];tables=[];hashes={};datafiles={}
    if ds=='hai':
        meta=csvrows(A/'variable_schema.csv');names=[v['column_name'] for v in meta]
        group=np.array([int(k[1]) for k in names])
        assert all(k.startswith(('P1_','P2_','P3_','P4_')) for k in names)
        for a in csvrows(A/'process_groups.csv'):assert np.array(names)[group==int(a['process'][1])].tolist()==a['channel_names'].split(';')
        def read(name):
            path=H/name;r=records[name]
            assert files[rel(path)]==r['sha256']
            x=pd.read_csv(path,usecols=['time']+names,low_memory=False)
            sec=pd.to_datetime(x.pop('time'),format='%Y-%m-%d %H:%M:%S',errors='raise').to_numpy(dtype='datetime64[s]').astype(np.int64)
            assert x.columns.tolist()==names and x.shape==(int(r['rows']),79)
            assert (sec[0],sec[-1])==(stamp(r['start_timestamp']),stamp(r['end_timestamp'])) and np.all(np.diff(sec)==1)
            v=x.to_numpy(dtype=np.float64)
            assert np.isfinite(v).all()
            return name,v,sec
        dev=[read('train%d.csv.gz'%i) for i in [1,2,3]]
        schema_train=fc.train_schema_hai(names,[x[:fc.normal_split(len(x))[0][1]] for _,x,_ in dev])
        old={a['column_name']:(a['variable_kind'],a['observed_unique_count_all_files']) for a in meta}
    else:
        cfg=js(sw/'cache_manifest.json');segmeta=js(t25);names=cfg['column_order']
        S=js(schema);profiles=next(x['variable_profiles'] for x in S['physical_files'] if x['file_name']=='SWaT_Dataset_Normal_v1.xlsx')
        assert len(set(names))==len(profiles)==51 and {a['name'] for a in profiles}==set(names)
        group=np.array([int(k[-3]) for k in names])
        assert all(k[-3:].isnumeric() for k in names) and set(group)==set(range(1,7))
        for k,h in cfg['known_t2_source_sha256'].items():assert files['dataset/Swat_2015/Physical/'+k]==h
        refdata=ref.read_text(encoding='utf8')
        for path in inputs[:3]:
            assert files[rel(path)] in refdata
        t=segmeta['normal_source']
        x=np.load(inputs[0],allow_pickle=False,mmap_mode='r')
        assert x.shape==(495000,51) and x.dtype==np.float32 and np.isfinite(x).all()
        sec=np.arange(len(x),dtype='i8')+stamp(t['first_timestamp'])
        assert sec[-1]==stamp(t['last_timestamp'])
        dev=[(t['source_file'],x,sec)]
        old={a['name']:(a['observed_value_kind'].removesuffix('_numeric'),a['unique_count']) for a in profiles}
        schema_train={}
        for j,name in enumerate(names):
            u=np.unique(x[:396000,j].astype('f8'))
            kind='constant' if len(u)==1 else 'discrete' if len(u)<=20 and np.all(u==np.round(u)) else 'continuous'
            schema_train[name]=dict(nonconstant=len(u)>1,variable_kind=kind,unique_train=len(u))
    for i,k in enumerate(names):
        v=schema_train[k]
        tables.append(dict(dataset=ds,channel=k,index=i,group=int(group[i]),**v,legacy_kind=old[k][0],legacy_unique=old[k][1],kind_changed=v['variable_kind']!=old[k][0],nonconstant_changed=v['nonconstant']!=(old[k][0]!='constant')))
    table(D/f'fd_{ds}_train_schema.csv',tables)
    def pack(role,segments):
        split=[]
        for seg,(filename,xx,ts,start,end) in enumerate(segments,1):
            n=end-start;rows=np.arange(start,end,dtype='i8');ss=np.full(n,seg,dtype='i8');sec0=ts[start:end]
            assert n>67 and np.all(np.diff(sec0)==1) and np.isfinite(xx[start:end]).all()
            split.append((xx[start:end],ss,rows,sec0))
            parts.append(dict(dataset=ds,role=role,seg=seg,filename=filename,first=start,stop=end,n=n,first_sec=int(sec0[0]),last_sec=int(sec0[-1]),dual_start=start+30,stage_start=start+63,common_start=start+67,stage_n=n-63,common_n=n-67,key_sha256=keyhash(ss,rows,sec0)))
        expected=fc.expected_counts(ds)
        x,seg,row,sec=[np.concatenate(v) for v in zip(*split)]
        if role!='train':
            for key,offset in [('stage',63),('common',67)]:assert len(seg)-offset*len(split)==expected[role+'_'+key]
        assert len(np.unique(sec))==len(seg)
        path=raw(ds,role)
        npz(path,x=x.astype('f8',copy=False),seg=seg,row=row,sec=sec,names=np.asarray(names),group=group)
        hashes[role]=sha(path)
        print(ds,role,len(x),'ready',flush=True)
    assert tuple(len(z) for _,z,_ in dev)==fc.N_ROWS[ds]
    for i,k in enumerate(['train','A','B']):pack(k,[(n,x,sec,*fc.normal_split(len(x))[i]) for n,x,sec in dev])
    dump(M/f'fd_{ds}_normal.json',dict(time=now(),raw=hashes,schema=sha(D/f'fd_{ds}_train_schema.csv'),names=names,group=group))
    test=[]
    if ds=='hai':
        times=np.concatenate([s for _,_,s in dev]);assert np.all(np.diff(times)>0)
        offsets=np.cumsum([0]+[len(s) for _,_,s in dev])
        for i,n in enumerate(fc.T_ROWS['hai'],1):
            fname,x,sec=read('test%d.csv.gz'%i)
            assert len(x)==n
            ix=np.searchsorted(times,sec);over=(ix<len(times))&(times[ix.clip(max=len(times)-1)]==sec)
            for a,b in fc.spans(over):
                j=np.searchsorted(offsets,ix[a],side='right')-1;l=ix[a]-offsets[j]
                s=l+b-a
                assert np.array_equal(sec[a:b],dev[j][2][l:s])
                ok=(x[a:b]==dev[j][1][l:s]).all(axis=1)
                rec=dict(dev=dev[j][0],dev_start=int(l),dev_stop=int(s),test=fname,test_start=a,test_stop=b,n=b-a,equal=int(ok.sum()),different=int((~ok).sum()),feature_hash=arrsha(x[a:b]))
                dup.append(rec)
                if not ok.all():mismatch.append(rec)
            for a,b in fc.spans(~over):test.append((fname,x,sec,a,b))
        table(D/'fd_hai_dedup.csv',dup)
        assert not mismatch and [(q['dev'],q['dev_start'],q['test'],q['test_start'],q['n']) for q in dup]==[('train1.csv.gz',0,'test2.csv.gz',118800,1),('train1.csv.gz',172800,'test3.csv.gz',0,43201)]
        assert [(int(n[4]),a,b) for n,_,_,a,b in test]==fc.test_spans(ds)
    else:
        x=np.load(inputs[1],mmap_mode='r');sec=np.load(inputs[2],mmap_mode='r')
        assert x.shape==(449919,51) and sec.shape==(449919,) and x.dtype==np.float32 and sec.dtype==np.int64
        breaks=np.flatnonzero(np.diff(sec)!=1)+1
        assert breaks.tolist()==[298837] and sec[298837]-sec[298836]==82
        for m,(a,b) in zip(segmeta['test_segments'],[(0,298837),(298837,449919)]):
            assert (sec[a],sec[b-1],b-a)==(stamp(m['start']),stamp(m['end_inclusive']),m['row_count'])
            test.append((m['source_file'],x,sec,a,b))
    pack('T',test)
    table(D/f'fd_{ds}_splits.csv',parts)
    assert all(sha(P/k)==v for k,v in files.items())
    dump(M/f'fd_{ds}_binding.json',dict(at=now(),raw=hashes,removed=dup,rows=parts,source=sha(M/f'fd_{ds}_source.json'),labels_loaded=False,notes='SWaT S1 float32 cache cast losslessly to f64. SWaT normal seconds from complete, audited T2.5 uninterrupted timeline. HAI original numeric f64 columns and naive timestamp seconds. Test is restricted to dedicated deduplication and frozen scoring.'))
if __name__=='__main__':
    for ds in sys.argv[1:]:
        if ds=='merge':
            table(D/'split_audit.csv',[v for d in ('hai','swat') for v in csvrows(D/f'fd_{d}_splits.csv')])
            continue
        try:fd(ds)
        except Exception:
            dump(R/'logs'/f'fd_data_error_{time.time_ns()}.json',dict(trace=traceback.format_exc()))
            traceback.print_exc()
