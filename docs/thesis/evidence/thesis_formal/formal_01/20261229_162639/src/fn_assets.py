"""FORMAL-01. Source/feature/training audit. No inference and no scores read here."""
from fn_base import *
from data.transforms import StandardScaler
from sklearn.preprocessing import StandardScaler as HAIStandard
def readcsv(p):
    with p.open(encoding="utf-8-sig",newline='') as f:return list(csv.DictReader(f))
versions={'hai':'HAI 21.03 79 variables','swat':'SWaT 2015 Official Physical Normal v1 / Attack v0 (51 variables)'}
labels={'swat':'SWaT','hai':'HAI21'}
roles={'hai':('train1/2/3 [:172800/181440/383040]','train1/2/3 [172800/181440/383040:end]'),'swat':('Normal v1 [0,396000)','Normal v1 [396000,495000)')}
T=P/'scripts/thesis'
def r0(d,s,names):
    w=weights_path(d,'REC',s);p=w.parent
    ref=scalednorm(d,'REC',s)
    a=js(p/'manifest.json')
    assert a['status']=='COMPLETED' and a['dataset']==labels[d] and a['seed']==s and a['formal_seed']==(s==1)
    assert a['method']=='R0 Final REC' and not any(a['restrictions'].values())
    files=[p/'manifest.json',P/'models/backbone_ae.py',T/'04_multiseed/run_stability_p1.py']
    files+=[bind(p/name,a['artifacts'][name]) for name in ['best.pt','protocol.json','feature_order.json','scaler_provenance.json','checkpoint_reference.json']]
    assert a['checkpoint_sha256']==sha(w)
    cp=js(p/'checkpoint_reference.json')
    if s==1:
        assert cp['source_sha256']==cp['copied_sha256']==a['checkpoint_sha256']
        f=bind(P/cp['formal_source'],a['checkpoint_sha256'])
        hist=f.parent/('rec_training_history.csv' if d=='hai' else 'training_history.csv')
        files.append(f)
    else:
        assert P/cp['checkpoint']==w and cp['sha256']==a['checkpoint_sha256']
        hist=bind(p/'training_history.csv',a['artifacts']['training_history.csv'])
    files.append(hist)
    proto=js(p/'protocol.json')
    assert proto['seed']==s and proto['architecture']=='R0 Final' and proto['window']==64 and proto['stride']==1
    assert proto['training']==dict(loss='SmoothL1Loss',optimizer='Adam',learning_rate=.001,weight_decay=.0001,batch_size=256,max_epochs=15,early_stopping_patience=4,checkpoint_selection='minimum_normal_validation_reconstruction_loss')
    assert proto['architecture_signature']['parameter_count']==sum(x.numel() for x in load_model(d,'REC','cpu',s).parameters())
    payload=torch.load(w,map_location='cpu',weights_only=True)
    if s!=1:assert payload['seed']==s and payload['training']==proto['training']
    epoch=payload.get('epoch',payload.get('best_epoch'))
    loss=payload.get('validation_loss',payload.get('best_validation_loss'))
    best=min(readcsv(hist),key=lambda r:float(r['validation_loss']))
    assert epoch==int(best['epoch']) and loss==float(best['validation_loss']),(epoch,loss,best)
    info=js(p/'scaler_provenance.json')
    assert info['fit_scope']=='Normal Train only' and info['formal_seed']==(s==1)
    eq(js(p/'feature_order.json')['features'],names,'R0 all features')
    if d=='swat':
        assert P/info['source']==ref and info['metadata']['fit_row_count']==396000
        assert info['metadata']['attack_rows_seen']==info['metadata']['validation_rows_seen']==0
        bind(ref,info['source_sha256']);runner=BASE/'run_swat2015_midterm_a0.py'
        files.extend([P/'data/swat2015_official.py',P/'configs/thesis/swat2015_midterm_seed1.yaml',T/'03_ablation/run_innovation1_a3a_swat.py'])
    else:
        assert P/info['artifact']==ref and info['artifact_sha256']==a['artifacts']['scaler.npz']
        assert info['train_boundaries']=={f'train{i+1}.csv.gz':v for i,v in enumerate([172800,181440,383040])}
        bind(ref,info['artifact_sha256']);runner=T/'02_collaboration/run_hai21_b1_real.py'
        files.append(T/'03_ablation/run_innovation1_a3b_hai.py')
    files.append(runner)
    files.append(FEAS/'src/rec.py')
    return files,runner,epoch,'minimum_normal_validation_reconstruction_loss','R0 BackboneAE(C,64,32,0.1), depthwise k3, SmoothL1; Adam(0.001,wd=1e-4), BS256, max15, patience4'
def baseline(d,m):
    w=weights_path(d,m);p=w.parent;aux=scalednorm(d,m).with_suffix('.json')
    path=E2/f'raw_scores/{d}/{METHODS[m]}/provenance.json';link=js(path);meta=js(aux)
    runner=BASE/('run_'+METHODS[m]+'_unified.py')
    assert P/link['pipeline_source']==runner and P/link['checkpoint']==w
    assert not link['test_labels_used_for_score'] and not link['test_tuning'] and not link['training']
    bind(w,link['checkpoint_sha256']);bind(scalednorm(d,m),meta['artifact_sha256'])
    assert meta['source_dataset_hash']==sourcehash(d)
    b=js(p/'manifest.json')
    assert b['status'].endswith('_BASELINE_COMPLETED')
    check=js(M/f'fn_{d}_{m}_1_inputs.json');assert check['train_only_scaler_exact']
    assert check['pins'][rel(runner)]==sha(runner)
    assert check['pins'][rel(w)]==link['checkpoint_sha256']
    files=[p/'manifest.json',p/'training_history.csv',p/'efficiency.json',runner,BASE/'run_lstm_ae_unified.py',path,aux,O/'thesis_baselines/baseline_manifest.json',T/'00_audit/recover_e2_r1d_artifacts.py',M/f'fn_{d}_{m}_1_inputs.json']
    document=P/'docs/thesis'/('baseline_'+{'GDN':'b3_gdn','USAD':'b2_usad','LSTM-AE':'b1_lstm_ae'}[m]+'.md')
    files.append(document)
    desc={'GDN':'history64 dim64 top5 forecast MSE, BS32 max30','LSTM-AE':'hidden64 full-window MSE, BS128 max100','USAD':'dual optimizers/decoders, sigmoid, official two-phase losses, BS256 max100'}[m]
    desc+='; Adam(0.001,wd=0), patience10'
    if m=='GDN':
        assert P/meta['source_script']==BASE/'run_lstm_ae_unified.py'
        assert b['protocol']['source_commit']=='9853899da860682669a134e4af315d036aab4eca'
    if m=='LSTM-AE':
        assert all(b['protocol_verification'].values())
        files.extend([BASE/'resume_lstm_ae_hai_exact.py',BASE/'resume_lstm_ae_hai.py'])
    if m=='USAD':assert all(b['protocol_checks'].values())
    loss='validation_loss1' if m=='USAD' else 'validation_loss'
    hist=[r for r in readcsv(p/'training_history.csv') if r['dataset']==labels[d]]
    if hist:
        epoch=int(min(hist,key=lambda r:float(r[loss]))['epoch'])
        decision='min V '+loss+'; normal history'
    else:
        assert d=='swat' and m in ['LSTM-AE','GDN']
        decision='min V '+loss+'; runner + completion manifest + E2-R1D checkpoint hash. Combined history retains HAI only.'
        if m=='GDN':
            report=document.read_text(encoding='utf-8')
            assert 'SWaT trained for 19 epochs' in report and 'Its best epoch was 9 with validation loss 0.11008502' in report
            epoch=9;decision+=' Epoch from B3 report.'
        else:
            decision+=' Epoch from B1 efficiency.'
            eff=js(p/'efficiency.json')
            epoch=next(v['SWaT']['best_epoch'] for v in eff.values() if isinstance(v,dict) and 'SWaT' in v)
    return files,runner,epoch,decision,desc
def assets(d):
    z,_=raw(d,'train',True);names=z['names'];pieces=split(z)
    assert [j-i for i,j in pieces]==([172800,181440,383040] if d=='hai' else [396000])
    if d=='hai':
        vs=O/'thesis_hai21_a0_audit/variable_schema.csv'
        eq([r['column_name'] for r in readcsv(vs)],names,'full 79 columns; type not used')
        stat=HAIStandard()
        for i,j in pieces:stat.partial_fit(z['x'][i:j])
        mean=stat.mean_;scale=stat.scale_
        dep=rel(vs)+' column_name only; all features. No variable_kind/nonconstant dependence.'
    else:
        stat=StandardScaler().fit(z['x'].astype(np.float32))
        mean=stat.mean_[0];scale=stat.effective_scale_[0]
        dep='All 51 Physical columns from normal source/cache. No value-profile filter.'
    out=[]
    for m,s in [('REC',1),('REC',42),('REC',43),('LSTM-AE',1),('USAD',1),('GDN',1)]:
        w=weights_path(d,m,s);q=scalednorm(d,m,s)
        if m=='REC':
            v=scaler(d,m,s)
            eq(mean,v['mean'],'same-train REC mean');eq(scale,v['scale'],'same-train REC scale')
            files,runner,best,selection,spec=r0(d,s,names)
            plan='REUSE FEAS errors + STAB endpoint_mae' if s==1 else 'FROZEN_FORWARD for missing per-channel errors. STAB only has mean.'
            sc='sklearn StandardScaler.partial_fit float64' if d=='hai' else 'data.transforms.StandardScaler float32'
            src=R/'src'/('fn_rec.py' if s==1 else 'fn_p1.py')
        else:
            files,runner,best,selection,spec=baseline(d,m)
            plan='FROZEN_FORWARD A/B/T. Fresh A med/IQR and per-span smoothing.' if m=='GDN' else 'FROZEN_FORWARD B; REUSE E2-R1D uncalibrated T MSE by complete window'
            sc='MinMax(0,1), clip=False, float32' if m=='USAD' else 'data.transforms.StandardScaler float64'
            src=R/'src'/('fn_gdn.py' if m=='GDN' else 'fn_baselines.py')
        pins=hashes(files+[w,q,src,Path(__file__),P/'data/transforms.py',M/f'fd_{d}_binding.json',M/f'fd_{d}_source.json',R/'src/fn_base.py',R/'src/fn_models.py',R/'protocol.json'])
        out.append(dict(dataset=d,method=m,seed=s,data_version=versions[d],train=roles[d][0],normal_selection=roles[d][1],selection=selection,best_epoch=best,architecture_loss=spec,scaler=sc,scaler_path=rel(q),scaler_sha256=sha(q),channel_order='|'.join(names),channel_order_sha256=hashlib.sha256('\n'.join(names).encode()).hexdigest(),variable_table=dep,source=rel(runner),source_sha256=sha(runner),original_keys='file/seg/raw row/second; fd_'+d+'_binding.json; common local >= 67',model=rel(w),model_sha256=sha(w),normal_sources_sha256=sourcehash(d),files_sha256=json.dumps(pins,sort_keys=True),handling=plan,retrained=False,train_only_scaler_exact=True))
        print('VERIFIED',d,m,s,best,flush=True)
    return out
def main():
    out=assets('swat')+assets('hai')
    assert len(out)==12
    table('fn_assets.csv',out)
    put(M/'fn_assets.json',dict(at=now(),count=len(out),sha256=sha(TAB/'fn_assets.csv'),gdn_metadata='E2-R1D GDN scaler source is B1 StandardScaler. GDN references the exact B1 BASE_PATH. Original same-file assertion rejected at path check; separate exact hashes validated, no algorithm change.'))
if __name__=='__main__':record(main)
