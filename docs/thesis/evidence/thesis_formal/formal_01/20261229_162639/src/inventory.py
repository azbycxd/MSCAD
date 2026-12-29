"""Lineage rows for computed F outputs. H/I separately labelled."""
from fm import *
from f_eval_v2 import needed
def run():
    fn=rows(tb/'fn_assets.csv');fd=rows(tb/'fd_assets.csv')
    assert len(fn)==12 and len(fd)==14
    master=[];met=rows(tb/'metrics.csv')
    for m in met:
        d=m['dataset'];method=m['method'];s=m['seed']
        parts=[]
        if method.startswith('STAGE'):parts=[('REC',s),('S2' if method=='STAGE_S2' else 'DUAL','1')]
        else:parts=[(method,s)]
        data=needed(fn,dataset=d,method='REC',seed=1)
        origkey=[cache/f'{d}_{role}_keys.npz' for role in 'ABT']
        files=[*origkey,mn/f'fd_{d}_source.json',mn/f'fd_{d}_binding.json',tb/f'fd_{d}_train_schema.csv',tb/'target_diff.csv',tb/'split_audit.csv',sc/f'{d}_{method}_{s}.npz']
        assert sha(files[-1])==m['score_sha256']
        versions=[];pre=[];order=[];handling=[];sources=[];deps=[];sel=[]
        for k,z in parts:
            if k in dual:
                r=needed(fd,dataset=d,method=k,seed=z)
                assert r['sha256']==needed(met,dataset=d,method=k,seed=z)['score_sha256']
                sel.append(r['selection']);pre.append(r['scaler']);versions.append(r['coef_sha256'])
                sources.append(r['source']);deps.append(r['feature_metadata']);handling.append(r['decision'])
                files.extend([mn/f'fd_{d}_{x}.json' for x in ['gate_plan','gate_lock','normal_lock','score_protocol','score_lock']]+[R/'src'/('fd_'+a+'.py') for a in ['fit','data','score']])
            else:
                r=needed(fn,dataset=d,method=k,seed=z)
                assert r['retrained']=='False' and r['train_only_scaler_exact']=='True'
                assert r['channel_order']==data['channel_order']
                versions.append(r['model_sha256']);sel.append(r['selection']);pre.append(r['scaler']);sources.append(r['source']);deps.append(r['variable_table']);handling.append(r['handling'])
                files.extend([mn/f'fn_{item}_{d}_{k}_{z}.json' for item in ['norm','blind']]+[tb/'fn_assets.csv'])
        if method.startswith('STAGE'):
            suffix='_w'+method.split('_W')[1] if '_W' in method else ''
            base='STAGE' if '_Q' in method else method
            if '_Q' in method:files.extend([mn/f'{d}_quantiles.json',R/'src/fp.py'])
            files.extend([mn/f'{d}_stage_s{s}{suffix}_{k}.json' for k in ['plan','lock','scores']]+[R/'src/fs.py',PK/'formal_core.py',cache/f'{d}_{base}_{s}_fit.npz'])
            handling.append('Same score, new strict B q' if '_Q' in method else 'Rebuilt A reference, new B threshold, reset per segment and split')
            sources.append('src/fs.py+formal_core.py')
        master.append(dict(nature=TAG,run_id=ID,dataset=d,method=method,seed=s,dependencies='+'.join(k+'@'+z for k,z in parts),data_version=data['data_version'],train=data['train'],V=data['normal_selection'],selection=' | '.join(sel),scaler=' | '.join(pre),column_order=data['channel_order'],variable_tables=' | '.join(deps),source=' | '.join(sources),model_hashes=' | '.join(versions),raw_keys='split_audit.csv and {dataset}_{A,B,T}_keys.npz: segment, row in original file, acquisition second',pins=json.dumps(ha(files),sort_keys=True),score_sha256=m['score_sha256'],handling=' | '.join(handling),supplementary_training=False))
    assert len(master)==62
    tab(tb/'asset_inventory.csv',master)
    inv=[('HAI 21.03','Official HAI, 3 train + 5 test, P1–P4','F and earlier development, labels and performance accessed','USED'),('SWaT 2015','Official Physical Normal v1 / Attack v0, P1–P6','F and earlier development, labels and performance accessed','USED'),('WADI.A2','Official WADI, WADI-A0.5 / B1-Final','Earlier source, attack binding and performance reviewed','USED'),('CoMuT','Historical/compatibility, synthetic','Earlier controlled mechanism experiments and labels','USED'),('Other local version names','Directory metadata only','No evidence of prior non-use, disjoint raw records, authorised splits or stage mapping','SEALED_UNVERIFIED')]
    tab(tb/'independent_inventory.csv',[dict(nature='I_ELIGIBILITY_ONLY',source=k,version_mapping=a,history=b,eligibility=c,new_test_opened=False) for k,a,b,c in inv])
    text(R/'independent.md',"""# 独立验证资格核查

**PENDING_INDEPENDENT_DATA**。本轮只核查既有记录。未打开新测试集，没有候选同时具有使用授权、未参与开发的访问证据和原始记录互斥证明。详见 tables/independent_inventory.csv。

- HAI 21.03 三个训练文件和五个测试文件，官方 P1–P4。虽已剔除共享记录，此前已用于方法开发。SWaT 2015 Physical Normal v1 与 Attack v0，官方 P1–P6，亦已多次分析。原始划分见 split_audit.csv。
- WADI.A2 已实施缺失值与攻击绑定审计和外部评价。CoMuT 的历史和兼容版本均已用于诊断。它们不能再作新留出，在此不重建工段或划分。其他版本的目录名或换种子不构成独立性证据。

## 下一次独立验证前须逐项留证

1. 取得数据授权及版本、发布日期、官方校验和，登记保管人、已有访问记录及隔离位置。核对历史项目、日志和作者知情范围，无从证明未参与开发则不启封。
2. 由数据保管方在隔离区比对原始记录指纹、采集时段和来源，不向模型开发者提供新测试特征、标签或分布。排除同原始数据的派生版本。
3. 封存 Train / V / A / B / Test 的文件、时间范围、标签精确映射、攻击事件身份及端点规则。记录缺测、硬断点、同秒冲突和重复排除依据。
4. 依据工艺文档冻结列顺序、工段映射、布尔量清单、输入尺度和门控。预先登记六行主表、对照、固定种子、原始代码、依赖环境及资源条件，保存哈希。
5. 仅在另行获准后由隔离执行者运行。先封存正常参考、阈值和盲分数再交评价者接入标签。按相同共同键报告 AP、F1、误报、事件前窗及命中，保留停止记录和所有反例。不得据此返回修改本轮 F。
""")
    print('asset inventory',len(master))
if __name__=='__main__':execute(run)
