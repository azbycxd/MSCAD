from normal import freeze
from common import *
from core import Audit
import traceback
from collections import Counter
def main():
    require(jread(RUN/'snapshots/tests_before.json')['exit_code']==0 and sha(RUN/'event_pairs.csv')==jread(RUN/'snapshots/02_event_check.json')['pairs_sha256'],'event stage and tests')
    extra=[O/'thesis_midterm_s1/a0_rec_baseline/thresholds.json',O/'thesis_s6_swat_phenomenon_audit/a0_validation_score_manifest.json',O/'thesis_midterm_s1/cache/attack_v0_features.npy',ROOT/'scripts/thesis/00_audit/score_swat2015_s6_a0_validation.py']
    log('freeze.py','normal only')
    missing={}
    for folder in [O,ROOT/'experiments',ROOT/'tmp',ROOT/'docs',REF/'docs/thesis/evidence']:
        records=[]
        if folder.is_dir():
            for root,dirs,filenames in os.walk(folder):
                dirs[:]=[x for x in dirs if x not in {'_deps','_tmp','__pycache__','thesis_diagnostics','.git'}]
                for name in filenames:
                    p=Path(root)/name
                    if p.suffix.lower() not in ('.npz','.npy','.parquet','.feather','.zip','.hdf5','.pkl','.csv','.zarr','.tar','.7z','.gz','.arrow','.h5'):continue
                    if any(k in str(p).lower() for k in ('comut','wadi','seed_42','seed_43')):continue
                    if p.suffix.lower()=='.csv' and not any(k in name.lower() for k in ['normal','valida','predict','residual','score','cross','s2','dual']):continue
                    records.append(str(p.relative_to(folder)))
        missing[str(folder)]=dict(exists=folder.is_dir(),count=len(records),checked_names=sorted(records))
    dump('snapshots/03_search.json',dict(utc=now(),search=missing,extra_inputs={str(p):sha(p) for p in extra},producer_review=['real_helper.py:169 val_predictions in memory','stats_v5.py:16-69 normal arrays returned in memory','run_validity_p1_v6.py:111-113 normal statistics only','real_v6.py:126-130 and evaluation_v5.py:55-69 Test only','ABL1 d2_no_gate contains absolute prediction disagreement, not observation residual','E1 sorted A only. STAB tail is a maximum.'],scope='two datasets, seed 1; file discovery only, no extra scoring'))
    for d in DATA:
        a=Audit(d,'NORMAL_FREEZE')
        try:
            doc=freeze(d,a)
            log('Normal',d,doc['thresholds'])
        except Exception as exc:
            log(d,traceback.format_exc());doc=dict(status='FAILED',reason=str(exc))
        dump('snapshots/03_normal_'+d+'.json',dict(**doc,checks=a.checks))
if __name__=='__main__':main()
