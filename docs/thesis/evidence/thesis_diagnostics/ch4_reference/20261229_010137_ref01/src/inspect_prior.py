from refcommon import *
import pyarrow.parquet as pq
for d in ['hai','swat']:
    n,b=load_F(d)
    print(d,[(k,v['dtype']) for k,v in b['arrays'].items()],n['history'])
    print([(k,v['dtype']) for k,v in n['cache'].items() if not k.startswith('ref_')])
print(js(Q/'replay_check.json')['common_mask'])
print(js(Q/'normal_freeze.json')['normal_hashes'].keys())
print(pq.ParquetFile(V/'scores_hai_S1.parquet').schema_arrow.names)
print('delivery',[(str(p.name),len(js(p/'delivery_files.json').get('files',{}))) for p in [F,P,Q]])
print('F',js(F/'protocol.json').keys())
print('V',js(V/'input_integrity.json').keys(),js(V/'manifest.json').keys())
print('p0r',js(Q/'normal_freeze.json').keys())
print('S',js(V/'replay_hai.json').keys())
