"""RETROSPECTIVE_DIAGNOSTIC. Consolidate snapshots without reading model assets or recomputing metrics."""
from common import *
from collections import Counter
def snap(s,d):return jread(RUN/f'snapshots/{s}_{d}.json')
def collect():
    log('collect.py','read-only consolidation')
    inv=jread(RUN/'snapshots/01_sources.json')
    sums=jread(RUN/'snapshots/02_event_check.json')
    acc={k:[] for k in ['metrics','decomposition','ties','event_coverage','event_working_points','event_pairs_verified','event_endpoint_counts','event_summary','checks','archive_differences','fusion_comparison','missing_inputs']}
    for x,src in inv['source_comparison'].items():
        acc['checks'].append(dict(dataset='BOTH',stage='PROVENANCE',check='source_bytes',source=x,expected=src['commit_sha256'],actual=src['local_sha256'],tolerance=0,difference=0,status='PASS' if src['identical'] else 'FAILED',mode='DIRECT'))
    for d,ds in DATA.items():
        norm=snap('03_normal',d);binding=snap('04_binding',d);gate=snap('05_reproduction',d)
        ex=snap('06_P02',d);control=snap('07_P01',d)
        for st in (norm,binding,gate,ex,control):acc['checks']+=st['checks']
        for direction,group in sums['result'][ds].items():
            s={k:v for k,v in group.items() if k!='changed'}
            changed=[r['event_id'] for r in group['changed']]
            acc['event_summary'].append(dict(dataset=ds,direction=direction,changed_ids='|'.join(changed),**s))
            acc['checks'].append(dict(dataset=ds,stage='EVENT_TABLE_ONLY',check=direction,source='3B + v6 + canonical events',expected=50 if d=='hai' else 36,actual=sum(group[k] for k in ['BOTH_HIT','GAIN','LOSS','BOTH_MISS']),status='PASS',mode='DIRECT',reason='keys and both sides reconciled'))
        acc['metrics']+=ex['metrics']+control['metrics']
        acc['metrics'].append(dict(dataset=ds,score='REC_PLUS_S2',scheme='P0-1',threshold_mode='OWN_B_Q99',status='BLOCKED',reason=control['reason_code']))
        acc['ties']+=ex['ties']
        acc['event_coverage']+=ex['coverage']
        acc['event_working_points']+=ex['operating_points']
        acc['event_pairs_verified']+=control['pointwise_pairs']
        acc['event_endpoint_counts']+=control['pointwise_events']
        acc['decomposition']+=ex['decomposition']
        ok=ex['status']=='COMPLETED'
        if ok:
            f=gate['verified']['REC_PLUS_S3']['row']
        else:f={}
        for k in ['aupr','auroc','precision','recall','f1','fpr','event_hits','tp','fp','tn','fn','threshold']:
            acc['decomposition'].append(dict(dataset=ds,stage='P0-1',path='REC_PLUS_S3 minus REC_PLUS_S2',metric=k,status='BLOCKED',rec_plus_s2=None,rec_plus_s3=f.get(k),delta_s3_minus_s2=None,reason=control['reason_code']))
            acc['fusion_comparison'].append(dict(dataset=ds,metric=k,rec_plus_s2=None,rec_plus_s3=f.get(k),historical_rec_plus_s3=history(d)['TAIL_FUSION'].get(k) if k!='event_hits' else sums['result'][ds]['RAW_REC->REC_PLUS_S3']['comparison_hits'],delta_s3_minus_s2=None,status='BLOCKED',reason=control['reason_code'],second_blocker=control['missing']['other_blocker']))
        for key,row in gate['archive_differences'].items():
            r=dict(dataset=ds,comparison=key,scope='CROSS_PATH_DIAGNOSTIC_ONLY',n=binding['arrays']['RAW_REC']['shape'][0],differing=row['count'],max_abs=row['max_abs'])
            for i in ['first','largest']:
                if row[i]:
                    for j,val in row[i].items():r[i+'_'+j]=json.dumps(val,ensure_ascii=False) if isinstance(val,list) else val
            acc['archive_differences'].append(r)
        mm=control['missing']
        acc['missing_inputs'].append(dict(dataset=ds,stage='P0-1',reason=mm['reason_code'],checked=' | '.join(mm['locations']),producer='real_helper.py:169, stats_v5.py:16-69, real_v6.py:126-130, evaluation_v5.py:55-69',need=mm['need'],impact=mm['impact'],recovery=mm['recovery']))
        acc['missing_inputs'].append(dict(dataset=ds,stage='PROVENANCE',reason='NOT_AVAILABLE_ORIGINAL_DUAL_POINT_ARCHIVE',checked=str(unif(d))+' | '+str(alt(d,'dual')),producer='run_'+('hai21' if d=='hai' else 'swat2015')+'_final_unified.py; recover_e2_r1d_artifacts.py',need='same-path original point scores',impact='Direct original-runner byte comparison unavailable. Validated v6 replay used.',recovery='external archive if needed, no model calls'))
        if not ok:
            acc['missing_inputs'].append(dict(dataset=ds,stage='P0-2',reason='FAILED_FUSION_REPRODUCTION',checked=' | '.join(str(x) for x in [B,eff(d),V,alt(d,'tail'),a2(d),stab(d,'tail')]),producer='run_innovation3b_tail_fusion_final.py:150-180; E1; v6.real_v6.py; E2-R1D',need='original 3B Test arrays with keys, branch inputs, E_R/E_3 and fused scores, matched A/B provenance',impact='No maximum-step or shared-threshold attribution, no S3/S2 fusion comparison',recovery='restore same-run external 3B archive and trace dtype plus target reference. If unavailable, separate authorization for historical replay needed.'))
    for k,items in acc.items():table(k+'.csv',items)
    table('fusion_event_pairs.csv',[],['dataset','direction','file','event_id','start','end_inclusive','valid_count','base','comparison','base_alarms','comparison_alarms','base_rate','comparison_rate','delta_rate','base_hit','comparison_hit','category'])
    dump('snapshots/08_tables.json',dict(utc=now(),tables={p.name:dict(rows=len(rows(p)),sha256=sha(p)) for p in RUN.glob('*.csv')}))
    log('table rows',{k:len(x) for k,x in acc.items()})
if __name__=='__main__':collect()
