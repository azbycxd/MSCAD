"""Provenance and final seal. This script never calls fit or scoring."""
from pair_base import *
import re
def seal():
    cfg=confirmed();allcheck(cfg)
    before=js(R/'intake.json');rb=js(R/'readback.json');ev=js(R/'evaluation.json')
    normal=js(R/'normal_lock.json');blind=js(R/'scores_lock.json')
    assert rb['evaluation']==sha(R/'evaluation.json') and rb['status']=='PASS'
    assert ev['score_lock']==sha(R/'scores_lock.json') and blind['normal']==sha(R/'normal_lock.json')
    verify_local(ev['tables'])
    assert ev['upper_file']==sha(R/'upper_bound.json')
    assert rb['program']==sha(R/'readback.py') and ev['script']==sha(R/'evaluate_pair.py')
    assert js(R/'adapter_lock.json')['runner']==sha(R/'run_pair_v2.py')
    assert sha(R/'logs/synthetic.txt')==normal['test_sha']
    assert [s for s in read(R/'logs/synthetic.txt').splitlines() if s.startswith('PASS ')]==['PASS hai 1583 1459 3510','PASS swat 1583 1459 3510']
    assert before['zip_sha256']==sha(Path.home()/'Downloads/MSCAD_CH4_STAGE_PAIR.zip')
    logs=[js(k) for k in sorted((R/'logs').glob('run_*.json'))]
    actions=[v['argv'][-1] for v in logs]
    assert actions.count('blind')==actions.count('freeze')==1
    assert all(v['status']=='PASS' for v in logs if v['argv'][-1] in ['freeze','blind'])
    summary={}
    for d in DS:
        rec=blind['datasets'][d];fr=normal['datasets'][d]
        verify(R/d/'normal/freeze.npz',fr['freeze']);verify_local(rec['files'])
        assert rec['status']==fr['status']=='PASS' and rec['start']>=normal['at'] and blind['at']<=ev['datasets'][d]['started']
        summary[d]=dict(roles={k:m['sha256'] for k,m in cfg['datasets'][d].items()},A_B=fr,blind=rec,
            exact_reproduction=ev['datasets'][d]['exact_stage'],old_events_exact=ev['datasets'][d]['exact_history'],segments=ev['datasets'][d]['segments'],
            keys=ev['datasets'][d]['keys'],point_labels=ev['datasets'][d]['labels'],independent_readback=rb['datasets'][d])
    inputs=len(cfg['source_files'])+len(cfg['evaluation_dependencies'])+sum(len(q) for q in cfg['datasets'].values())
    gitfinal=check_git()
    assert before['git']==gitfinal
    assert not list((R/'tmp').iterdir())
    info=dict(status='PASS',task='CH4-STAGE-PAIR',at=now(),pin_check_count=inputs,zip_sha256=before['zip_sha256'],package_unchanged=True,
        exact_original_guard_and_runner=True,protocol_sha256=sha(R/'protocol.json'),normal_lock_sha256=sha(R/'normal_lock.json'),scores_lock_sha256=sha(R/'scores_lock.json'),
        per_dataset=dict(normal_fit_calls=1,blind_replay_calls=1),datasets=summary,history_files_unchanged=True,history_stored_hashes_checked=True,
        synthetic='2/2 PASS, key corruption rejected',synthetic_sha=normal['test_sha'],verified_table_rows=rb['table_metrics_checked'],
        invocations=[dict(argv=v['argv'],start=v['start'],finish=v['finish'],status=v['status']) for v in logs],
        engineering_notes=['Initial adapter attempted file hashing on index bytes. Repaired before protocol lock.','Original unit process exit=0. Wrapper expected only PASS lines but got progress lines too. run_pair_v2 filters PASS lines only. No real score call before repair.'],
        preserved_errors=[rel(k) for k in sorted((R/'logs').glob('run_*.json')) if js(k)['status']=='FAILED'],
        git_before=before['git'],git_after=gitfinal,index_unchanged=True,training=False,inference=False,ridge_refit=False,test_tuning=False,primary_overwrite=False,
        old_3B=cfg['parent_rules']['old_3B'])
    play=r"""# CH4-STAGE-PAIR 重放说明

RETROSPECTIVE_DIAGNOSTIC。本次运行已结束。以下命令仅供日后另获授权时复核，不在原目录内重放。环境为原论文 Python 3.10.19、NumPy 2.2.5、scikit-learn 1.7.2。需要完整、同源的 GUARD、SHIFT、CONSTANT 与其历史评价依赖，以及原项目 HEAD、索引与 Git 状态。历史程序会对来源实行校验。

## 原执行顺序

1. 只读核对工作树，校验原压缩包及 SHA256SUMS，登记 intake.json 并冻结 protocol.json。两份 GUARD 源码逐字节相同。
2. 在 src 内执行 python -B test_pair.py，使用隔离临时目录。两套合成输入和错键拒绝均通过。正常 A/B 先共同完成，每个数据集只调用一次 stage_pair.fit。两个 freeze.npz 的哈希全部记录在 normal_lock.json 后才读取 T。每个数据集只调用一次 stage_pair.evaluate_blind。在 scores_lock.json 固化后方可接入历史标签。
3. 评价入口只导入旧库函数，不启动旧写入入口。evaluate_pair.py 调用 GUARD 的 events、原 get_ground_truth 和 he.rates、ranking、delta、mean_e，按原端点和分段核对历史表。readback.py 从现有数组读取报警、标签与索引，独立验证。report_pair.py 的文字仅适用于已核对的原结果。所有表和检查均保留全精度。
4. [复现记录](reproduction.json)保留时间、原命令、哈希与故障。第一次 Git 索引读取和合成日志解析失败发生在正式评分前。首次脚本和日志保留在 logs。重放使用修正后的 run_pair_v2.py，不需要复刻错误。

## 复核命令

在论文项目根目录执行。先在 outputs/thesis_diagnostics/ch4_stage_pair 下创建全新时间戳目录，在其中只放本包 src、原 intake.json 和本次根目录的 Python 文件，建立空 logs、tmp。保留原 intake 以便对照 Git 摘要和附件哈希。请将 NEW_TIMESTAMP 换成新目录名。所有文件以独占方式创建，旧输出不能复用为新目的地。

~~~powershell
$ErrorActionPreference = 'Stop'
$env:GIT_OPTIONAL_LOCKS = '0'
$env:PYTHONUTF8 = '1'
$env:PYTHONIOENCODING = 'utf-8'
$env:PYTHONDONTWRITEBYTECODE = '1'
$py = 'python'
$q = (Resolve-Path 'outputs/thesis_diagnostics/ch4_stage_pair/NEW_TIMESTAMP').Path
$env:TEMP = "$q\tmp"
$env:TMP = "$q\tmp"
$env:TMPDIR = "$q\tmp"
function Invoke-StagePairCheck([string]$FileName, [string[]]$StepArgs) {
    & $py -B "$q\$FileName" @StepArgs
    if ($LASTEXITCODE -ne 0) { throw $FileName }
}
Invoke-StagePairCheck 'run_pair_v2.py' @('protocol')
Invoke-StagePairCheck 'run_pair_v2.py' @('synthetic')
Invoke-StagePairCheck 'run_pair_v2.py' @('freeze')
Invoke-StagePairCheck 'run_pair_v2.py' @('blind')
Invoke-StagePairCheck 'evaluate_pair.py' @()
Invoke-StagePairCheck 'readback.py' @()
Invoke-StagePairCheck 'report_pair.py' @()
Invoke-StagePairCheck 'seal_pair.py' @()
~~~

历史观测、模型、评分逻辑和论文均不属于可写范围。原工作树及封存依赖若发生变化，应保留差异并按任务书停止依赖项，不可替换原始哈希或放宽门槛。
"""
    with (R/'REPLAY.md').open('x',encoding='utf8') as f:f.write(play)
    links=re.findall(r'\]\(([^)]+)\)',read(R/'REPORT.md'))
    assert all((R/k).is_file() or k in ('reproduction.json','delivery_files.json') for k in links)
    save('reproduction.json',dict(info,links=len(links)))
    items=local(x for x in R.rglob('*') if x.is_file())
    save('delivery_files.json',dict(task='CH4-STAGE-PAIR',status='COMPLETED',files=items,at=now()))
    verify_local(js(R/'delivery_files.json')['files'])
    assert all((R/k).is_file() for k in links) and check_git()==gitfinal
    print('SEALED',len(items),'inputs',inputs,'files are intact. Report links:',len(links))
    print('delivery',sha(R/'delivery_files.json'),'unchanged index',gitfinal['index'])
if __name__=='__main__':seal()
