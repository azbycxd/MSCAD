"""Local-only review archive + full run SHA256 inventory. No git mutation."""
from fm import *
from zipfile import ZipFile,ZIP_DEFLATED
import re
def run():
    git0=check_git()
    assert js(R/'status.json')['status']=='FORMAL_01_P0_P1_COMPLETED'
    required='asset_inventory split_audit target_diff thresholds main ch3 ch4_pairs locked events swat_no28 efficiency seeds sensitivity'.split()
    for x in required:assert (tb/(x+'.csv')).is_file()
    for k in ['P0','P1']:validate(js(mn/f'{k}_blind.json')['files'])
    for d in dslist:
        for z in ['train','A','B','T']:
            f=cache/f'{d}_{z}_raw.npz'
            assert sha(f)==js(mn/f'fd_{d}_binding.json')['raw'][z]
    summary=js(mn/'readback.json')
    a=js(mn/'fe_summary.json')
    note=dict(task='FORMAL-01',nature=TAG,run_id=ID,unit_tests={'formal':12,'delivery':11,'success':True},source_hash_checks='pass',exact_readback=summary,normal_model_assets=12,dual='7641165 natural endpoint scores exact',efficiency={k:a[k] for k in ['status','processes','rounds','n_totals','max_batch_delta','B_batch1_vs_offline_alarm_differences']},history='H verified existing replay',I='PENDING_INDEPENDENT_DATA',review_omits='weights, evaluation input arrays, original data, per-point scores, all executable code, raw logs',git_index_unchanged=git0)
    dest=R/'FORMAL_01_REVIEW.zip'
    receipt=mn/'delivery_checks.json'
    if not receipt.exists():dump(receipt,note)
    assert js(receipt)==note
    wanted=[R/k for k in ['REPORT.md','E6.md','status.json','independent.md','REPLAY.md','protocol.json']]
    wanted.extend(f for f in tb.glob('*.csv') if not f.name.startswith(('P0_','P1_')) and not re.match('fd_(hai|swat)_(thresholds|target_diff|assets|splits)',f.name))
    wanted.extend([mn/k for k in ['delivery_checks.json','readback.json','history_H.json','H_controls.json','source_compatibility.csv','P0_eval_adapter.json','fe_unit.json','formal_lock.json']])
    wanted.extend(f for f in (R/'figures').iterdir() if f.suffix in ['.csv','.pdf','.svg','.png'] and f.stem!='01_precision_recall')
    names={rel(f) for f in wanted}
    assert len(names)==len(wanted)
    for path in wanted:
        assert path.is_file() and not path.is_symlink() and path.resolve().is_relative_to(R)
        if path.suffix in ['.json','.md','.csv','.svg']:
            s=read(path)
            assert not re.search(r'-----BEGIN [^-]*PRIVATE KEY|gh[pousr]_[a-zA-Z0-9]{32,}|github_pat_|AKIA[A-Z0-9]{16}|[a-zA-Z]:[/\\]Users[/\\]',s),path
    for a in re.findall(r'\]\(([^)]+)\)',read(R/'REPORT.md')):
        assert a in names or a=='SHA256SUMS.txt',a
    inner=''.join(sha(R/k)+'  '+k+'\n' for k in sorted(names))
    if not dest.exists():
        with ZipFile(dest,'x',compression=ZIP_DEFLATED,compresslevel=7) as z:
            for k in sorted(names):z.write(R/k,k)
            z.writestr('REVIEW_SHA256SUMS.txt',inner)
            z.writestr('SHA256SUMS.txt',inner)
    with ZipFile(dest) as z:
        assert z.testzip() is None and set(z.namelist())==names|{'REVIEW_SHA256SUMS.txt','SHA256SUMS.txt'}
        assert z.read('REVIEW_SHA256SUMS.txt')==z.read('SHA256SUMS.txt')==inner.encode()
        for k in names:assert hashlib.sha256(z.read(k)).hexdigest()==sha(R/k)
    print('review',len(names)+2,dest.stat().st_size,sha(dest),flush=True)
    check_git()
    digest=R/'SHA256SUMS.txt'
    files=sorted(p for p in R.rglob('*') if p.is_file() and p!=digest and 'tmp' not in p.relative_to(R).parts)
    assert not any(f.is_symlink() or not f.resolve().is_relative_to(R) for f in files)
    roster=''.join(sha(f)+'  '+rel(f)+'\n' for f in files)
    if not digest.exists():text(digest,roster)
    assert read(digest)==roster and check_git()==git0
    print('full verification',len(files),'files',sum(f.stat().st_size for f in files),'bytes',sha(digest))
if __name__=='__main__':run()
