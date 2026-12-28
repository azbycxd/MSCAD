"""Final checks are read-only on inputs, and exclusive-create within this run."""
from integrate import *
import re
from PIL import Image
def bad_numeric(v):
    raise ValueError('non-finite JSON '+v)
def main():
    log('python -B src/seal.py')
    f=frozen();start=js(D/'git_before.json');m=js(D/'input_manifest.json')
    result=js(D/'decision.json');lock=js(D/'receipts/lock.json')
    req(result['execution_status']=='COMPLETED' and result['audit_label']==TAG,'status')
    req(result['normal_freeze']==lock['digest'] and result['protocol']==sha(D/'protocol.json'),'references')
    for r in ('hai_labels','attribution','hai_metrics','cap','persistence'):
        req(js(D/'receipts'/f'{r}.json')['recorded_utc']>lock['recorded_utc'],'late labels '+r)
    t=js(D/'receipts/finaltests.json')
    req('28 passed' in t['output'] and not t['code'],'pytest')
    for k,v in t['files'].items():req(sha(D/'tests'/k)==v,k)
    check=collections.Counter(i['status'] for i in read('checks'))
    req(check==dict(PASS=12,HISTORICAL_FAILURE=1,NOT_TRIGGERED=1,LIMITATION=2),check)
    data={}
    for p in sorted(D.glob('*.csv')):
        rec=rows(p)
        req(len(rec)>0 and all(r['audit_label']==TAG and None not in r and all(isinstance(v,str) and v.strip().lower() not in ('nan','+inf','-inf','inf') for v in r.values()) for r in rec),p)
        data[p.name]=len(rec)
    for path in D.rglob('*.json'):
        if path.is_relative_to(D/'tmp'):continue
        json.loads(path.read_text(encoding='utf-8-sig'),parse_constant=bad_numeric)
    e=read('event_changes');ee=event_merge()
    req(len(e)==len(ee)>0,'all event counts')
    for a,b in zip(e,ee):req(all(a[k]==str(v) for k,v in b.items()),'event ledger')
    for met,info in result['HAI21']['primary'].items():
        r=one('hai_metrics',mask='PURGED64',file='all',method=met)
        req(all(float(r[k])==v for k,v in info.items()),met)
    req(len(result['cap'])==12,'cap summary')
    for info in result['cap']:
        r=one('cap_metrics',**{k:info[k] for k in ['dataset','mask','file','method']})
        for k,v in info.items():req(r[k]==('' if v is None else str(v)),(k,r[k],v))
    rr=one('swat_attribution',segment='all',cohort='FP',unit='AIT201')
    req(all(float(rr[k])==v for k,v in result['SWaT']['AIT201'].items()),'AIT201')
    for q in read('swat_attribution'):
        req(int(q['necessary_n'])+int(q['remaining_n'])==int(q['original_n']),'conservation')
        req(sum(int(q[c+'_n']) for c in ['necessary_and_sufficient','necessary_only','sufficient_only','neither'])==int(q['n']),'confusion')
    for q in read('cap_steps'):
        req(int(q['tp_added'])-int(q['tp_removed'])==int(q['delta_tp']) and int(q['fp_added'])-int(q['fp_removed'])==int(q['delta_fp']),'steps')
    for q in read('cap_metrics')+read('hai_metrics'):
        req(int(q['tp'])+int(q['fn'])==int(q['positive']) and int(q['fp'])+int(q['tn'])==int(q['negative']) and int(q['negative'])+int(q['positive'])==int(q['n']),'ledger')
    rep=(D/'REPORT.md').read_text(encoding='utf8')
    for s in [TAG,'358,488','68,433','214,153','0.583971','0.626652','0.703730','0.420144','FAILED_FUSION_REPRODUCTION']:
        req(s in rep,s)
    ars=re.findall(r'\]\(([^)]+)\)',rep)
    for target in ars:
        if target not in ['delivery_files.json','integrity.json']:req((D/target).is_file(),target)
    images={}
    for p in sorted((D/'figures').glob('*.png')):
        with Image.open(p) as pic:
            images[p.name]=list(pic.size);pic.verify()
    req(len(images)==3,'plots')
    with np.load(C/'hai_masks.npz',allow_pickle=False) as z:
        for k,v in result['HAI21']['samples'].items():req(int(z[k].sum())==v,k)
    external={}
    for manifest in (m,js(D/'baseline_inputs.json')):
        for raw,v in manifest['files'].items():
            path=Path(raw)
            spec=(v['sha256'].lower(),v['bytes'])
            req(external.setdefault(path,spec)==spec,('conflict',str(path)))
    log('readback',len(data),'csvs,',len(e),'event rows,',len(external),'unique protected inputs')
    altered=[]; nbytes=0; post={}
    for p,(digest,size) in external.items():
        req(p.is_file(),str(p))
        actual=sha(p);actual_len=p.stat().st_size
        if (actual,actual_len)!=(digest,size):altered.append(str(p))
        nbytes+=actual_len;post[str(p)]={'sha256':actual,'bytes':actual_len}
    req(not altered,altered)
    idx=protect();req(idx==m['index'] and start['remote']==git('remote','-v'),'git final')
    req(len(start['status'])==len(git('status','--short','--untracked-files=all')),'status')
    log('protected bytes',nbytes,'unchanged; index',idx,'readback passed')
    save('integrity.json',status='PASS',task='CH4-REF-01',inputs_verified=len(post),bytes_verified=nbytes,
        original_pins=m['hashes_verified'],changed_inputs=altered,initial_manifest=sha(D/'input_manifest.json'),baseline_manifest=sha(D/'baseline_inputs.json'),
        git=dict(branch=start['branch'],head=start['head'],before_index=start['index_hash'].lower(),after_index=idx,initial_status_entries=len(start['status']),worktree_status_equal=True,staged_and_work_diffs_equal=True,remote_equal=True),
        checks=dict(check),protocol_sha256=result['protocol'],normal_sha256=result['normal_freeze'],lock_utc=lock['recorded_utc'],labels_only_for_evaluation_after_freeze=True,
        previous_3B_preserved=result['SWaT']['previous_3B'],test_output=t['output'].strip(),test_receipt=sha(D/'receipts/finaltests.json'),
        readback=dict(csv_rows=data,events_agree=True,summary_cells_agree=True,masks_agree=True,plots=images,report_links=len(ars),json_finite=True),files=post)
    inventory={}
    for p in sorted(D.rglob('*')):
        if not p.is_file() or p.is_relative_to(D/'tmp') or p==D/'delivery_files.json':continue
        inventory[p.relative_to(D).as_posix()]=dict(sha256=sha(p),bytes=p.stat().st_size)
    save('delivery_files.json',files=inventory,count=len(inventory),excluded=['tmp/','delivery_files.json'])
    stored=js(D/'delivery_files.json')
    req(stored['files']==inventory and all(sha(D/k)==v['sha256'] for k,v in inventory.items()),'final hash')
    req(all((D/a).is_file() for a in ars) and protect()==idx,'last check')
    print('sealed',len(inventory),'delivery manifest SHA256',sha(D/'delivery_files.json'))
if __name__=='__main__':main()
