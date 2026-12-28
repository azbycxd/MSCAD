"""RETROSPECTIVE_DIAGNOSTIC. Last readback and file index, no metric computation."""
from protect import *
import re, ast
def reject(x):raise ValueError('Nonfinite JSON: '+x)
def strict(p):return json.loads(p.read_text(encoding='utf-8-sig'),parse_constant=reject)
def inventory(base):
    return {str(p.relative_to(base)):dict(bytes=p.stat().st_size,sha256=sha(p)) for p in sorted(base.rglob('*')) if p.is_file()}
log('python -B src/seal.py')
f=verify_files()
require(f['ok'],'final rehash')
m=strict(RUN/'input_manifest.json');d=strict(RUN/'decision.json')
require(f['after_sha256']==jread(RUN/'integrity.json')['files']['after_sha256'],'input unchanged')
require(sha(RUN/'input_manifest.json')==d['inputs_sha256'],'manifest')
require(inventory(OLD)==m['prior_stop']['retained'],'first stop intact')
for k,v in m['phase_receipts'].items():require(sha(RUN/k)==v['sha256'],k)
require(all(x['identical'] for x in m['reference']['definition_checks'].values()),'code compatibility')
for p in RUN.rglob('*.py'):ast.parse(p.read_text(encoding='utf8'),filename=str(p))
for p in RUN.rglob('*.json'):strict(p)
for p in RUN.glob('*.csv'):
    with p.open(encoding='utf8',newline='') as source:
        reader=csv.reader(source);h=next(reader);require(h[0]=='audit_label',p.name)
        for i,r in enumerate(reader,2):require(len(h)==len(r) and r[0]==TAG and not any(t.lower() in ('nan','inf','infinity','-inf','-infinity') for t in r),str((p.name,i)))
s=(RUN/'REPORT.md').read_text(encoding='utf8')
for word in ['FAILED',TAG,'0.7083902505978713','BLOCKED_MISSING_NORMAL_S2','0.617897','T2-E06','T2-E19','T2-E14','0.206775',str(RUN/'decision.json'),str(RUN/'REPORT.md')]:
    require(word in s,word)
for x in re.findall(r'\]\(([^)]+)\)',s):require(x=='delivery_files.json' or (RUN/x).is_file(),x)
for k in ['coverage','pairs','pairs_verified','endpoint_counts']:require((RUN/('event_'+k+'.csv')).is_file(),'event file')
g=postcheck();require(g['ok'],'git state')
log('final checks passed: input hashes, reports, 14 CSVs, strict JSON, earlier stop directory, script syntax, git delta. Historical reproduction FAILED remains.')
index=inventory(RUN)
dump('delivery_files.json',dict(utc=now(),algorithm='SHA256 on exact file bytes',scope='retrospective diagnostics only',root_file={str(ROOT/BRIEF):sha(ROOT/BRIEF)},
     current_dir=RUN,files=index,own_listing='delivery_files.json (no self digest)',prior_dir=OLD,prior_files=m['prior_stop']['retained'],
     git=g,final_input_sha256_matches=f['unchanged'],table_checks=f['table_hash_and_row_checks'],publication_checks='COMPLETED',diagnostic_status=d['status']))
delivery=strict(RUN/'delivery_files.json')
for k,v in delivery['files'].items():require(sha(RUN/k)==v['sha256'],k)
require(postcheck()['ok'],'postdelivery git')
print('verified',len(index)+1,'files, earlier stop files',len(delivery['prior_files']),delivery['git']['changes_since_first'],'status',d['status'])
