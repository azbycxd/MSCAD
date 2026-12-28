"""RETROSPECTIVE_DIAGNOSTIC. P0-1 dependency checks and permitted single-branch evidence."""
from reproduce import *
def main():
    log('comparator.py','P0-1 after both P0-2 outcomes')
    earlier={d:jread(RUN/f'snapshots/06_P02_{d}.json') for d in DATA}
    for d,ds in DATA.items():
        a=Audit(d,'P0-1');gate=jread(RUN/f'snapshots/05_reproduction_{d}.json')
        nrm,key,y,vals,ar,ad=values(d);events=spans(d)
        row,counts=record(d,'RAW_S2',vals['RAW_S2'],y,'HISTORICAL',nrm,events,a)
        row.update(status='COMPLETED',evidence='v6 single S2 diagnostic only')
        methods={k:x['counts'] for k,x in gate['verified'].items()};methods['RAW_S2']=counts
        pointrows=[];pairs=[];reconciled={}
        for info,_,_,sl in events:
            id=info['event_id'];n=info['valid_count']
            cs={k:m[id] for k,m in methods.items()};rs={k:t/n for k,t in cs.items()}
            if id=='T2-E14':
                a.record('T2-E14 n,required,REC,S2,S3,TAIL','direct counts',[152,16,0,1,23,0],[n,(n+9)//10,cs['RAW_REC'],cs['RAW_S2'],cs['RAW_S3'],cs.get(F)])
            pointrows.append(dict(**info,required=(n+9)//10,**{k+'_alarms':v for k,v in cs.items()},**{k+'_rate':v for k,v in rs.items()}))
            for l,r in [('RAW_REC',F),('RAW_REC','RAW_S3'),('RAW_S2','RAW_S3')]:
                if l in cs and r in cs:pairs.append(pair(info,l,r,rs,cs,'verified stored scores; exact integer gate','ENDPOINT_CHECK'))
        original=rows(RUN/'event_pairs.csv')
        old=index_by(original,lambda t:(t['dataset'],t['file'],t['event_id'],t['start'],t['end_inclusive'],t['base'],t['comparison']))
        for x in pairs:
            prior=old[tuple(x[k] for k in ['dataset','file','event_id','start','end_inclusive','base','comparison'])]
            require(x['category']==prior['category'] and all(abs(x[k]-float(prior[k]))<=1e-15 for k in ['base_rate','comparison_rate']),'event table change')
        a.record('endpoint_vs_event_pairs','canonical verified pairs',len(pairs),len(pairs),reason='SWaT official fusion remains EVENT_TABLE_ONLY' if d=='swat' else '')
        skill=[x for x in rows(V/'sensitivity_skill_only.csv') if x['dataset']==d]
        require({x['score'] for x in skill}=={'S2','S3'} and all(x['target_set']=='SKILL_ONLY_SUPPLEMENTARY' and x['included_in_decision']=='False' for x in skill),'skill-only metadata')
        a.record('sensitivity_file_scope_only','v6 sensitivity_skill_only.csv','SKILL_ONLY_SUPPLEMENTARY',skill[0]['target_set'],mode='HISTORICAL_RECORD')
        status=earlier[d]['status']=='COMPLETED'
        # A review of persisted split/shape, production scripts and archive index is mandatory.
        search=jread(RUN/'snapshots/03_search.json');inv=jread(RUN/'snapshots/01_sources.json')['files']
        p=V/f'shared_predictions_{d}.npz'
        require(inv[str(p)]['arrays']['z']['shape'][0]==len(y) and not nrm['normal_s2_available'],'scope changed: explicit new Normal S2 proof required')
        def unexpected():raise RuntimeError('unexpected newly available artifact needs an explicit re-audit')
        code=p01_guard(False,True,status,unexpected)
        missing=dict(dataset=ds,stage='P0-1',reason_code='BLOCKED_MISSING_NORMAL_S2',other_blocker=None if status else 'FAILED_FUSION_REPRODUCTION',
           locations=[str(p),str(V/f'scores_{d}_S2.parquet'),str(V/f'per_target_scores_{d}.parquet'),str(V/f'normal_reference_{d}.csv'),str(a1(d)/'stage_D_scores.npz'),str(AB/f'innovation2/d2_no_gate/{d}/validation_scores.npz'),str(eff(d)),str(stab(d,'tail')/'validation_tail_scores.npz'),*search['search'].keys()],
           full_search='snapshots/03_search.json',producer_review=search['producer_review'],need='Same frozen D2 sequence on full legal Normal Validation, or aligned z and pred_cross / abs(z-pred_cross) with ordered targets, per-target scales, file/local key, exact provenance. A and paired B required.',
           segments=nrm['segments'],test='AVAILABLE; same shared Cross as S3',normal='missing per-point Normal S2; summaries do not reconstruct ECDF or B',impact='no E2 evidence, tau_2, REC_PLUS_S2, delta or fusion-pair events',recovery='RESTORE_EXTERNAL_ARCHIVE; if unavailable, separate authorization required for prediction replay / refitting. No recovery attempted.')
        a.record('Normal_S2_A_and_B','archive inventory','per-point aligned Normal S2','not found',mode='NOT_AVAILABLE',reason=missing['reason_code'])
        doc=dict(dataset=ds,utc=now(),status='BLOCKED',reason_code=missing['reason_code'],dependency_guard=code,missing=missing,checks=a.checks,metrics=[row],pointwise_pairs=pairs,pointwise_events=pointrows,phase2_snapshot_sha256=sha(RUN/f'snapshots/06_P02_{d}.json'),single_S2_status='COMPLETED',REC_PLUS_S2=None,delta_AP=None)
        dump(f'snapshots/07_P01_{d}.json',doc)
        log(d,'S2',row['aupr'],row['event_hits'],'checked pairs',len(pairs),missing['reason_code'],code)
if __name__=='__main__':main()
