"""RETROSPECTIVE_DIAGNOSTIC. Optional setup for a new, separate replay directory.
Equivalent to the two read-only PowerShell captures for this run. NOT run for the initial capture.
"""
from protect import *
if __name__=='__main__':
    require(RUN.parent==O/'thesis_diagnostics/residual_fusion','new child folder only')
    require({p.name for p in RUN.iterdir()}=={'src','tests'},'copy only src and tests to an empty run')
    require((ROOT/BRIEF).is_file(),'task file required')
    (RUN/'tmp').mkdir()
    (RUN/'snapshots').mkdir()
    dump('git_before.json',current())
    hashes=[dict(Path=str(B/n),Hash=sha(B/n).upper()) for n in ['manifest.json','innovation3b_summary.json','cross_dataset_metrics.csv','hai_event_metrics.csv','swat_event_metrics.csv']]
    with (RUN/'snapshots/source_hashes_3b.json').open('x',encoding='utf8') as f:
        json.dump(hashes,f,indent=2)
