"""独立的合成输入集成测试。临时目录中不含真实数据，绝不用于论文指标。"""
import tempfile, zipfile
from pathlib import Path
import contextlib
import io
import numpy as np
import mscad_fusion as m
from sklearn.metrics import average_precision_score,roc_auc_score

def archive(path, **arrays):
    with zipfile.ZipFile(path, 'x') as z:
        for name, a in arrays.items():
            with z.open(name+'.npy','w',force_zip64=True) as f:
                np.save(f,a,allow_pickle=False)

def fixture(root):
    o=root/'outputs'
    d=o/'thesis_diagnostics'
    f=d/'ch4_feasibility/20261229_000743_phase1'
    q=d/'residual_fusion/20261228_154541_p0r'
    k=d/'ch4_reference/20261229_010137_ref01'
    v=o/'thesis_validity/p1_residual_controls_v6'
    s=o/'thesis_stability/hai/rec/seed_1'
    for directory in (s,f/'cache',f/'receipts',q/'normal',k/'cache',v):
        directory.mkdir(parents=True)
    rng=np.random.default_rng(28)
    cols=['fake_%d'%i for i in range(79)]
    ts=cols[2:56]
    g=np.repeat(np.arange(1,5),[38,22,7,12])
    ks,tm,dt,ar,seg,files=[],[],[],[],[],{}
    for i,n in enumerate([43138,45298,95698]):
        idx=np.arange(30,n+63)
        use=idx>=63
        a=use & (idx<63+n//2)
        time=idx+1000000*i
        name='normal/train%d_validation_predictions.npz'%(i+1)
        source='train%d.csv.gz'%(i+1)
        pp=[rng.standard_normal((len(idx),54)) for _ in range(3)]
        np.savez(q/name,source_file=source,target_order=ts,z=pp[0],pred_self=pp[1],pred_cross=pp[2],
                 file_code=np.full(len(idx),i),valid=use,is_A=a,is_B=use&~a,raw_index=idx,timestamp=time)
        files[name]=dict(sha256=m.sha(q/name))
        seg.append(dict(file=source,validation_start=0,end_exclusive=n+63))
        ks.append(np.column_stack((np.full(n,i),idx[use])))
        tm.append(time[use]);ar.append(a[use])
        dt.append(np.column_stack([np.abs(y[use]-pp[2][use]).max(1) for y in pp[:2]]))
    key=np.vstack(ks);time=np.concatenate(tm);ds=np.vstack(dt);ia=np.where(np.concatenate(ar))[0]
    ib=np.where(~np.concatenate(ar))[0]
    r=rng.random((len(key),79),dtype=np.float32)
    R=r.mean(1)
    def stages(x):
        return np.column_stack([x[:,g==j].mean(1,dtype='f8') for j in range(1,5)])
    def tail(ref,x):
        return -np.log10((len(ref)+1-np.searchsorted(ref,x))/(len(ref)+1))
    def local(x,ref):
        return np.column_stack([tail(ref[:,i],x[:,i]) for i in range(4)]).max(1)
    lr=stages(r)
    ref=np.sort(lr[ia],axis=0)
    tau=float(np.quantile(local(lr[ib],ref),.99))
    archive(f/'cache/hai_normal.npz',r=r,key=key,time=time,a=ia,b=ib,ref_R_real=ref)
    h=m.sha(f/'cache/hai_normal.npz')
    m.write_json(f/'normal_freeze.json',dict(datasets=dict(hai=dict(file_hash=h,map=dict(columns=cols,targets=ts),groups=dict(R_real=g.tolist())))))
    ed=[np.sort(ds[ia,j]) for j in range(2)]
    er=np.sort(R[ia])
    np.savez(q/'hai_normal_only.npz', keys_63=key,D2_A=ds[ia,0],D2_B=ds[ib,0],D3_A=ds[ia,1],D3_B=ds[ib,1],ECDF_R=er,ECDF_2=ed[0],ECDF_3=ed[1])
    tau2,tau3=[float(np.quantile(np.maximum(tail(er,R[ib]),tail(ed[i],ds[ib,i])),.99)) for i in range(2)]
    m.write_json(q/'normal_freeze.json',dict(target_order=ts,segments=seg,predictions=files,normal_parameters={'S2':[[0,1]]*54,'S3':[[0,1]]*54},
        normal_sha256=m.sha(q/'hai_normal_only.npz'),tau_2=tau2,tau_3=tau3))
    n=401690
    keep=np.ones(n,bool);keep[-43202:]=False
    idx=np.tile(np.arange(63,63+n//5),5)
    fi=np.repeat(np.arange(1,6),n//5)
    times=idx+fi*1000000
    archive(k/'cache/hai_masks.npz',file=fi,idx=idx,time=times,PURGED64=keep)
    m.write_json(k/'normal_freeze.json',dict(artifacts={'cache/hai_masks.npz':m.sha(k/'cache/hai_masks.npz')},
        datasets=dict(hai=dict(normal_columns=cols,targets=ts,sha256=h,FEAS_E1={'R_real':dict(value=tau)}))))
    y=np.zeros(n,dtype='i1')
    ev=[]
    for j in range(50):
        start=200+j*360
        end=start+178+int(j<47)
        y[start:end]=1
        ev.append(dict(start=start,end=end,id='sim_%d'%j,high=j<19,onset=int(times[start]),offset=int(times[end-1])))
    r=rng.random((n,79),dtype=np.float32);R=r.mean(1)
    z,a,c=(rng.standard_normal((n,56)) for _ in range(3))
    raw=np.abs(a[:,2:]-c[:,2:]);d3=raw.max(1)
    d2=np.abs(z[:,2:]-c[:,2:]).max(1)
    np.savez(v/'shared_predictions_hai.npz',label=y,valid_endpoint=np.ones(n,bool),local_index=idx,timestamp=times,
        file_id=np.repeat(['test%d.csv.gz'%j for j in range(1,6)],n//5),z=z,pred_self=a,pred_cross=c,
        target_order=cols[:56],primary_target_order=ts,S3_formal=d3,S3_formal_raw=raw)
    del z,a,c,raw
    m.write_json(v/'shared_source_hai.json',dict(prediction_archive_sha256=m.sha(v/'shared_predictions_hai.npz')))
    np.savez(s/'test_raw_scores.npz',label=y)
    archive(f/'cache/hai_verified.npz',file=fi,idx=idx,time=times,r=r,R=R,D=d3)
    m.write_json(f/'receipts/hai_binding.json',dict(cache=m.sha(f/'cache/hai_verified.npz'),events=ev))
    refs=[]
    for name,xx,th in [('R_real',local(stages(r),ref),tau),('REC+S2',np.maximum(tail(er,R),tail(ed[0],d2)),tau2),
                       ('REC+S3',np.maximum(tail(er,R),tail(ed[1],d3)),tau3)]:
        alarm=xx>th;tp=int(alarm[y==1].sum());fp=int(alarm[keep&(y==0)].sum())
        hits=sum(10*int(alarm[x['start']:x['end']].sum())>=x['end']-x['start'] for x in ev)
        refs.append(dict(mask='PURGED64',method=name,file='all',threshold=th,tp=tp,fp=fp,aupr=average_precision_score(y[keep],xx[keep]),
                         auroc=roc_auc_score(y[keep],xx[keep]),f1=2*tp/(tp+fp+8947),event_hits=hits))
    m.csv_write(k/'hai_metrics.csv',refs)

if __name__=='__main__':
    with tempfile.TemporaryDirectory() as temp:
        root=Path(temp)
        fixture(root)
        print('合成输入生成完毕，开始检查全量维度的运行路径。',flush=True)
        with contextlib.redirect_stdout(io.StringIO()):
            m.run(root)
        dst=next((root/'outputs/thesis_diagnostics/ch4_local_fusion').iterdir())
        assert m.js(dst/'decision.json')['status']=='COMPLETED'
        assert len((dst/'events.csv').read_text(encoding='utf-8-sig').splitlines())==351
        assert len((dst/'metrics.csv').read_text(encoding='utf-8-sig').splitlines())==8
        print('合成缓存端到端测试通过，测试数据和输出将自动清理。')
