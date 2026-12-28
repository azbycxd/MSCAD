"""RETROSPECTIVE_DIAGNOSTIC. Read-only evidence and git recheck."""
from common import *
OLD=RUN.parent/'20261228_135052_p0'
BRIEF='MSCAD_P0_Residual_Fusion_Codex.md'
def current():
    return dict(utc=now(),head=git('rev-parse','HEAD')[0],branch=git('branch','--show-current')[0],
        status=git('status','--short','--untracked-files=all'),remote=git('remote','-v'),
        work=git('diff','--stat'),index=git('diff','--cached','--stat'))
def postcheck():
    baseline=jread(RUN/'git_before.json')
    first=jread(OLD/'git_before.json')
    after=current()
    delta={}
    for k in ('head','branch','remote','status','work','index'):
        if after[k]!=baseline[k]:delta[k]=[baseline[k],after[k]]
    new=sorted(set(after['status'])-set(first['status']))
    lost=sorted(set(first['status'])-set(after['status']))
    ok=not delta and not lost and new==['?? '+BRIEF] and all(after[k]==first[k] for k in ('head','branch','remote','work','index'))
    return dict(ok=ok,after=after,changes_since_first=dict(added=new,removed=lost),differences_since_retry=delta)
def verify_files():
    sources=jread(RUN/'snapshots/01_sources.json')
    prev=jread(OLD/'snapshots/01_sources.json')
    before={k:v['sha256'] for k,v in sources['files'].items() if 'sha256' in v}
    extras=jread(RUN/'snapshots/03_search.json')['extra_inputs']
    for k,v in extras.items():
        require(before.get(k,v)==v,'conflicting initial hashes')
        before[k]=v
    original=Path(r'C:\Users\jiusi\Downloads')/BRIEF
    check={k:sha(k) if Path(k).is_file() else None for k in before}
    difference={k:[v,check[k]] for k,v in before.items() if v!=check[k]}
    olddiff=[k for k,v in prev['files'].items() if v.get('sha256')!=check.get(k)]
    table_check={k:sha(RUN/k)==v['sha256'] and len(rows(RUN/k))==v['rows'] for k,v in jread(RUN/'snapshots/08_tables.json')['tables'].items()}
    linked={'event_pairs.csv':sha(RUN/'event_pairs.csv')==jread(RUN/'snapshots/02_event_check.json')['pairs_sha256']}
    for d in DATA:
        for key,src,ref in [('source_snapshot_sha256','03_normal_'+d,'01_sources'),('normal_snapshot_sha256','04_binding_'+d,'03_normal_'+d),('phase2_snapshot_sha256','07_P01_'+d,'06_P02_'+d)]:
            linked[src]=sha(RUN/'snapshots'/(ref+'.json'))==jread(RUN/'snapshots'/(src+'.json'))[key]
    task_sha=sha(ROOT/BRIEF)
    brief_ok=sha(original)==task_sha=='d8ff126abb8d092f66e806f1947777d0011a6b43cc3c36aa1e9298510799762a'
    ok=not difference and not olddiff and all(table_check.values()) and all(linked.values()) and brief_ok
    return dict(ok=ok,algorithm='SHA256 on unmodified file bytes',before_count=len(before),unchanged=len(before)-len(difference),after_sha256=check,changed=difference,
        matches_first_inventory=len(prev['files'])-len(olddiff),first_inventory_differences=olddiff,table_hash_and_row_checks=table_check,stage_links=linked,brief_original=original,brief_sha256=task_sha,brief_copy_identical=brief_ok)
if __name__=='__main__':
    log('python -B src/protect.py')
    f=verify_files();g=postcheck()
    status='COMPLETED' if f['ok'] and g['ok'] else 'FAILED'
    print(status,f['before_count'],f['unchanged'],f['changed'],f['first_inventory_differences'],f['stage_links'],g['changes_since_first'],list(g['differences_since_retry']))
    dump('integrity.json',dict(utc=now(),status=status,files=f,git=g,old=OLD,root_copy=ROOT/BRIEF))
    require(status=='COMPLETED','protection failure')
