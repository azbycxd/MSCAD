"""Readback of P0-R reports, provenance and protected file hashes. No prediction or scoring."""
from base_r import *
from collections import Counter
import re

def verify_repository():
    start=js(D/'git_before.json')
    now=state()
    require(all(start[k]==v for k,v in now.items()),'worktree state changed')
    require(not Path(start['index_path']+'.lock').exists(),'index lock')
    require(sha(start['index_path'])==start['index_sha256'].lower()==js(D/'integrity.json')['index_before'],'Git index mismatch')

def reject(v):
    raise ValueError(v)

def main():
    out='delivery_files.json'
    require(not (D/out).exists(),'already sealed')
    log('python -B src/seal.py','begin local readback')
    verify_repository()
    for p in D.rglob('*.py'):
        ast.parse(p.read_text(encoding='utf-8-sig'),filename=str(p))
    for p in D.rglob('*.json'):
        json.loads(p.read_text(encoding='utf-8-sig'),parse_constant=reject)
    sizes={}
    for p in D.glob('*.csv'):
        records=rows(p)
        require(records and all(x.get('audit_label')==TAG and None not in x and None not in x.values() for x in records),p)
        require(not any(v.strip().lower() in {'-inf','+inf','inf','nan','-infinity','infinity','+infinity'} for x in records for v in x.values()),p)
        sizes[p.name]=len(records)
    for name,n in [('normal_segments',6),('fusion_event_pairs',50),('event_coverage',50),('event_pairs',150),('working_points',2),('normal_stats',54),('blocked_swat',2)]:
        require(sizes[name+'.csv']==n,name)
    status=js(D/'decision.json')
    require(status['status']==js(P/'decision.json')['status']=='FAILED','old P0 failure preserved')
    require(status['HAI21']['status']=='COMPLETED' and status['SWaT']['new_metrics'] is None,'outcomes')
    require(all(not r[k] for r in rows(D/'blocked_swat.csv') for k in ['aupr','auroc','delta_AP','threshold']),'blocked metrics')
    require(status['checks']==dict(Counter(x['status'] for x in rows(D/'checks.csv'))),'checks')
    require(status['tests']['after']==js(D/'snapshots/tests_after.json')['passed']==56,'tests')
    body=(D/'REPORT.md').read_text(encoding='utf-8')
    links=re.findall(r'\]\(([^)]+)\)',body)
    require(len(links)>20 and TAG in body and 'FAILED_FUSION_REPRODUCTION' in body,'report')
    for link in links:
        require(link==out or ((D/link).resolve().is_relative_to(D) and (D/link).exists()),link)
    f=js(D/'normal_freeze.json')
    c=js(D/'hai_comparison.json')
    replay=js(D/'replay_check.json')
    require(f['utc']<replay['utc']<c['utc'],'order')
    require(c['freeze_sha256']==replay['freeze_sha256']==sha(D/'normal_freeze.json'),'freeze')
    require(c['reproduction_sha256']==sha(D/'replay_check.json'),'replay')
    require(f['normal_stats_sha256']==sha(D/'normal_stats.csv') and f['reference_sha256']==sha(V/'normal_reference_hai.csv'),'stats')
    pins={name:x['sha256'] for name,x in f['predictions'].items()}
    require(len(pins)==3,'predictions')
    pins['hai_normal_only.npz']=f['normal_sha256']
    require(set(pins)=={p.relative_to(D).as_posix() for p in D.rglob('*.npz')},'only allowed local normal arrays')
    for k,h in pins.items():require(sha(D/k)==h,k)
    require(sha(next((D/'protocol').glob('*.md')))==BRIEF,'task file')
    i=js(D/'integrity.json')
    protected=i['initial_and_verified_digests']
    require(len(protected)==i['source_files']==i['unchanged']==221,'input size')
    for p,h in protected.items():
        check_share(p)
        require(sha(p)==h,p)
    verify_repository()
    log('Local delivery checks passed',len(protected),'unchanged inputs, index unchanged,',len(links),'report links checked. Prior SWaT failure retained.')
    records={}
    for p in sorted(D.rglob('*')):
        if p.is_file():
            require(p.resolve().is_relative_to(D) and p.suffix.lower() in {'.md','.json','.py','.csv','.log','.npz','.txt'},p)
            records[p.relative_to(D).as_posix()]=dict(bytes=p.stat().st_size,sha256=sha(p))
    save(out,delivery_verification='PASS',scientific_status=status['status'],HAI21='COMPLETED',SWaT=status['reason_code'],
         local_only=True,uploaded=False,run_id=D.name,excluded_self=out,files=records,file_count_excluding_self=len(records),
         protected_files_verified=len(protected),index_sha256=i['index_before'],git_unchanged=True,tests=status['tests'],
         csv_rows=sizes,report_links=len(links),normal_files=pins,earlier_report_render_issue='Resolved in report_r.py. See snapshots/report_failure.json. No rerun of scientific calculations.')
    sealed=js(D/out)['files']
    require({p.relative_to(D).as_posix() for p in D.rglob('*') if p.is_file()}==set(sealed)|{out},'unexpected files')
    for k,v in sealed.items():require(sha(D/k)==v['sha256'] and (D/k).stat().st_size==v['bytes'],k)
    verify_repository()
    print('Readback PASS',len(sealed),'files plus manifest. SHA256',sha(D/out))
if __name__=='__main__':main()