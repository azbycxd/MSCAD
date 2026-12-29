"""Create the final research status, review notes and execution record."""
from fm import *
from replay import commands
def run():
    p=proto();check_git()
    assert 'Ran 12 tests' in read(R/'logs/test_formal.txt')
    tests=sorted((R/'logs').glob('accept_*.txt'))[-1]
    assert 'Ran 11 tests' in read(tests) and read(tests).strip().endswith('OK')
    for x in ['P0','P1']:
        validate(js(mn/f'{x}_blind.json')['files'])
    for d in dslist:
        validate(js(mn/f'fd_{d}_source.json')['inputs'])
    for k in ['fn_assets','fd_assets']:
        if k=='fn_assets':
            for a in rows(tb/'fn_assets.csv'):validate(json.loads(a['files_sha256']))
    for a in rows(tb/'asset_inventory.csv'):validate(json.loads(a['pins']))
    for a in rows(mn/'source_compatibility.csv'):assert a['comparison']=='exact'
    validate(p['inputs']);validate(js(mn/'H_controls.json')['inputs'])
    validate(js(mn/'P0_complete.json')['dependencies'])
    assert js(mn/'history_H.json')['status']=='PASS' and js(mn/'H_controls.json')['passed']
    assert js(mn/'readback.json')['result']=='PASS'
    for x in (R/'src').glob('*.py'):compile(read(x),str(x),'exec')
    assert len(rows(tb/'events.csv'))==3751 and len(rows(tb/'fixed_events.csv'))==1089
    remarks=[('历史 CoMuT 范围检查','rmj-short-mode-correlation-on-2 的 S2 AP 为 1.0000000000000002','原值保留，逐项精确匹配 39 对指标，未改容差','manifests/H_controls.json'),('GDN SWaT 和 HAI 验源','标准化器记录指向 B1 共用函数，最初的同文件断言失败','单独核对模型和正式调用的 B1 标准化器哈希及 Train 数值','manifests/fn_assets.json'),('共同界限 J 数据形状','随包函数内部使用逐点 jf，返回每工段 j，初次评价报形状冲突','跨列 any，与共同报警和 J 独有并集逐点相等，保持原分数','manifests/P0_eval_adapter.json'),('E6 表回读','仅报警版本诊断字段在其余行留空，初版字典键比较失败','按原 CSV 全列核验空值，保留原始计时','logs/fe_collection_readback.json')]
    tab(tb/'repair_log.csv',[dict(item=a,original=b,resolution=c,evidence=d) for a,b,c,d in remarks])
    stage_keys={'E1':'main.csv','E2':'ch3_pairs.csv','E3':'target_diff.csv','E4':'ch4_pairs.csv','E5':'locked.csv','E6':'efficiency.csv'}
    stat=dict(task='MSCAD FORMAL-01',run_id=ID,at=time0(),nature=TAG,status='FORMAL_01_P0_P1_COMPLETED',H=dict(status='VERIFIED_ARCHIVE_AND_PRIOR_REPLAY',tables=4,guard=85,stage_pair=57,new_H_replay=False,v6_controlled_targets=6,v6_comut_cases=13,swat_3B='FAILED_FUSION_REPRODUCTION'),
        P0=dict(status='COMPLETED',rows=34,results={k:dict(status='COMPLETED',file='tables/'+v,sha256=sha(tb/v),datasets=dslist) for k,v in stage_keys.items()}),
        P1=dict(status='COMPLETED',new_rows=28,seeds=[1,42,43],reused_seed=1,R0='Frozen checkpoints. Same-key STAB MAE exact for seeds 42/43',W='8,16,32; W16 exact',q='0.985,0.990,0.995; score reuse',cartesian=False,tables=['seeds','seed_pairs','seed_stats','seed_delta_stats','sensitivity']),
        I=dict(status='PENDING_INDEPENDENT_DATA',review='completed',new_test_opened=False,reason='尚无可证未参与开发、原始记录互斥且获准启封的外部数据',file='independent.md'),
        units=[dict(dataset=r['dataset'],method=r['method'],seed=int(r['seed']),sha256=r['score_sha256'],status='PASS',action=r['handling']) for r in rows(tb/'asset_inventory.csv')],
        research={'主表种子1的AP与F1提升':'支持，限六行与当前共同端点','事件覆盖全面领先':'不支持','S3对同构S2的增量':'混合，HAI21三次小幅提升，SWaT无一致正增量，两套均无新增命中','保护提高后半响应':'支持响应恢复，同时增加误报','动态校正无损降误报':'不支持','SWaT跨种子稳定':'不支持','轻量化':'混合，紧凑版节省存储，完整排序版时延和包体代价明显','独立泛化':'未决'},
        tests=dict(attachment=12,delivery=11,readback=js(mn/'readback.json'),R0_and_baselines=12,dual_exact=7641165,resource_processes=26,rounds=130,online_B_binary_differences=0),repair_log='tables/repair_log.csv',input_versions=dict(git=p['git_head'],publication=p['source'],protocol=sha(R/'protocol.json'),frozen_inputs=len(p['inputs']),index=check_git()),
        experiment_boundaries=dict(neural_training=False,normal_ridge_refit=True,required_frozen_inference=True,PA=False,test_tuning=False,history_changed=False,paper_changed=False,git_writes=False,external_upload=False),missing_F_cells=[],files=dict(report='REPORT.md',table='tables/main.csv',replay='REPLAY.md',tables='tables',figures='figures',local_verification='SHA256SUMS.txt',review='FORMAL_01_REVIEW.zip'))
    dump(R/'status.json',stat)
    text(R/'REPLAY.md',f"""# FORMAL-01 复核与数值重放

运行 {ID}，主协议哈希 {stat['input_versions']['protocol']}。实验目录位于项目根目录下的 {proj(R)}。全部 CSV 在 tables，下游表用 dataset、method、seed、mask、score_sha256 关联。只读审阅包不含数据、系数、模型或逐点分数。包内用 REVIEW_SHA256SUMS.txt，下面的全目录命令只适用于本地项目。

## 只读验证

在 D:/workspace/python/mscad-thesis 根目录使用已有 p310 环境。在 PowerShell 中执行以下命令。无参数时只校验文件，不执行模型。

~~~powershell
$python = 'D:/soft/anaconda3/envs/p310/python.exe'
$run = '{proj(R)}'
& $python -B "$run/src/replay.py"
~~~

SHA256SUMS.txt 覆盖本次目录下协议、报告、状态、日志、脚本、测试、全部表、模型包、评分、缓存、图和审阅 ZIP。排除清单自身与 tmp。单独的原始输入指纹在 protocol.json、manifests/*、tables/fn_assets.csv 和 tables/asset_inventory.csv。CHECKS 与 START 保持在原附件目录。控制台日志和中途报错保留在 logs。tests/test_delivery.py 会写独立的时间戳验收日志，非只读核验入口。

## 依赖与重放次序

使用现有 p310，Python 3.10.19、NumPy 2.2.5、scikit-learn 1.7.2、PyTorch 2.12.1+cu126。运行设备、同步、线程、首段取样和定义见 E6.md。需要本地原始授权数据、历史输出、只读 mscad-github 依据快照、v6 的 _deps、既有基线依赖和微软雅黑字体。即使同名文件也须先验证哈希。独立数据不在重放范围。

仅在后续明确批准另一次数值重放时，可在上述命令末尾追加 --fresh 和未使用的 YYYYMMDD_HHMMSS。它仅在同一 formal_01 父目录创建新目录，验证输入，复制本次必要源码，重建起始记录及隔离环境，执行原包 audit_history.py .、test_formal.py .，然后按以下依赖顺序运行，再执行 tests/test_delivery.py。默认不会重跑。这个新目录入口本轮未再次执行，已实际运行并核验的是下列单元。本轮部分独立单元并行，清单按依赖串列。新运行不会复制本次报告和结论。若环境、版本、权限或结果有差异，应隔离原因后再判断。

~~~text
{chr(10).join(commands())}
~~~

fd_* 正常求解和回读线程数 2，资源子进程 1。均从项目根以 python -B 调用对应 src 下文件。任务原输入保留在 MSCAD_FORMAL_01。严禁直接启动写死历史输出路径的旧入口。恢复时以单元正常锁、评分凭证、键及输入哈希为准，不能将失败单元的部分文件当作成功。这里没有神经补训和中断中的训练状态。E6 每次测试真实计时会受系统负载影响，核对时保留五轮分布。

## 表与图

- H 的原始口径在 history_H 和 H_*，I 仅 independent_inventory。F 主表是 main，ch3、ch4 复用同一结果和哈希。seed_stats、seed_delta_stats 给出样本标准差与范围。去 28 的其余种子配对在 seed_pairs，过滤 mask 为 NO28。
- 每个固定路径的前窗和首次报警保留于 fixed_events，其余在 events。非零延迟与攻击前报警须结合解释。NO28 只剔除评价端点，不重新计算时间状态。
- P0_blind 和 P1_blind 是两批评分封存凭据。src/check_results.py 对分数、A/B 校准、原始键、报警、真实标签、事件及成对差值进行交叉复核，结果在 manifests/readback.json。W 的最小源码差异在 manifests/guard_w*.diff。修复见 tables/repair_log.csv。
- 正式 PR 图采用 01_precision_recall_steps 反映并列分数的跳跃。首次连线稿仅留本地。图按召回率分组保留首尾和极值，全精度 PR 数组保存在 figures/pr_raw.npz，所有 AP 用完整端点计算。另两组为事件覆盖和开销。制图数据为 figures 下三个 CSV，正式图均提供 PNG、SVG、PDF。
""")
    print('status, replay, repair log',len(stat['units']))
if __name__=='__main__':execute(run)
