from assemble import *
import re,platform,sklearn
def seal():
    log('python -B src/seal.py')
    ms=rows(U/'metrics.csv');ev=rows(U/'events.csv');pairs=rows(U/'pairs.csv')
    decision=js(U/'decision.json')
    req(len(ms)==14 and len(ev)==594 and len(pairs)==11 and decision['core_completed']==5,'CSV cardinality')
    req(len(rows(U/'hai_focus_events.csv'))==18,'focus')
    for p in U.glob('*.csv'):
        for r in rows(p):
            req(None not in r and r['nature']==tag and not any(v is None or v.lower() in ('nan','inf','-inf') for v in r.values()),p)
    for p in U.rglob('*.json'):js(p)
    metric={(r['dataset'],r['method']):r for r in ms}
    blocked=metric['swat','S2_constant']
    req(all(not blocked[name] for name in ('TP','FP','hits','threshold','AP','AUROC','F1','B_rate')),'no fabricated metrics')
    req(blocked['status']==decision['SWaT_optional_S2']=='BLOCKED_MISSING_NORMAL_S2','optional')
    report=(U/'REPORT.md').read_text(encoding='utf8')
    req(tag in report and '0.6572402' in report and '0.1445851' in report and 'BLOCKED_MISSING_NORMAL_S2' in report,'report anchors')
    for f in re.findall(r'\]\(([^)]+)\)',report):
        if f not in ('integrity.json','delivery_files.json'):req((U/f).is_file(),f)
    all_hits={};nchecks=0;completed=0
    locked_at=js(U/'normal_freeze.json')['utc']
    req(max((U/f'logs/{d}_scores.json').stat().st_mtime_ns for d in ('hai','swat'))<min((U/f'logs/{d}_eval.json').stat().st_mtime_ns for d in ('hai','swat')),'score receipts before eval')
    for d in ('hai','swat'):
        state,sc,f,y,ee=get_ground_truth(d)
        req(locked_at<sc['utc'],'ordering')
        eq(sc['formal_max_abs'],0,'raw v6')
        req(sha(C/f'{d}_scores.npz')==sc['test']['sha256'],'readback')
        if d=='hai':
            with np.load(L/'scores.npz') as old:
                for m in rules['L_rows']:eq(old[m],f[m],m)
                eq(f['endpoint'],old['endpoint'],'endpoint')
        for m in sc['methods']:
            row=metric[d,m];completed+=1
            a=f[m]>float(row['threshold']);eq(a,f[m+'_alarm'],'stored alarm')
            eq(arrsha(a),sc['alarm_hash'][m],'alarm hash')
            eq([int(row[k]) for k in ['positive','negative','events']],counts[d][2:],'denominators')
            for key,b in [('TP',a&y),('FP',a&~y),('TN',~a&~y),('FN',~a&y)]:eq(b.sum(),int(row[key]),key)
            near(float(row['AP']),average_precision_score(y,f[m]),'AP')
            near(float(row['AUROC']),roc_auc_score(y,f[m]),'AUROC')
            near(float(row['B_rate']),int(row['B_alarms'])/int(row['B_n']),'B alarm fraction')
            eq(float(row['threshold']),state['method'][m]['tau'],'threshold')
            nchecks+=len(y)
            data={v['event_id']:v for v in ev if v['dataset']==d and v['method']==m}
            eq(len(data),len(ee),'support')
            flags=np.zeros(counts[d][0],bool)
            flags[f['endpoint']]=a
            hits=set();rates=[]
            for v in ee:
                i=str(v['id']);r=data[i];q=flags[v['start']:v['end']]
                n=len(q);z=int(q.sum())
                eq([n,z],[int(r['endpoints']),int(r['alarms'])],'event total')
                eq(str(10*z>=n),r['hit'],'hits')
                if 10*z>=n:hits.add(i)
                rates.append(z/n);near(z/n,float(r['coverage']),'coverage')
            eq(len(hits),int(row['hits']),'events')
            near(float(row['avg_coverage']),np.mean(rates),'mean')
            if d=='hai':eq(sum(data[k]['high19']=='True' for k in hits),int(row['high19_hits']),'HIGH')
            all_hits[d,m]=hits
    eq([[p['left'],p['right']] for p in pairs],rules['paired']['hai']+rules['paired']['swat'],'only required pairs')
    for p in pairs+rows(U/'historical_pairs.csv'):
        a=(p['dataset'],p['left']);b=(p['dataset'],p['right'])
        for k in fields:near(float(p['delta_'+k]),float(metric[a][k])-float(metric[b][k]),'delta '+k)
        req(set(p['new'].split())==all_hits[a]-all_hits[b] and set(p['lost'].split())==all_hits[b]-all_hits[a],'event identities')
    for name in rules['new_HAI']:
        r=metric['hai',name];h=all_hits['hai',name]
        goals=[len(h)>45,h>=all_hits['hai','stage_REC'],int(r['TP'])>=5389,int(r['FP'])<=4203]
        g=decision['HAI_event_goals'][name]
        req(all(goals)==g['event_goal'] and list(g['checks'].values())==goals,'goals')
    inputs=verify_manifest(check=True)
    tests=js(U/'logs/tests.json')
    req(tests['passed'] and tests['tests']==10,'synthetic')
    sha0=gitguard()
    log('readback PASS',inputs,completed,nchecks,len(ev),len(pairs))
    save(U/'integrity.json',dict(nature=tag,status='PASS',inputs_unchanged=inputs,git_index_initial=js(U/'git_before.json')['index'],git_index_after=sha0,git_status_and_diff_unchanged=True,
        normal_lock=sha(U/'normal_freeze.json'),both_score_receipts_before_evaluation=True,synthetic_tests=tests['tests'],full_score_vectors=completed,scores_checked=nchecks,events_checked=len(ev),pairs_checked=len(pairs),historical_explanatory_pairs=2,zero_alarm_differences=True,source_labels_identical=True,old_metrics_tolerance=1e-12,swat_optional='not available',failed_attempts=[x.name for x in (U/'logs').glob('error*.json')],environment={'python':platform.python_version(),'numpy':np.__version__,'sklearn':sklearn.__version__}))
    info={p.relative_to(U).as_posix():statfile(p) for p in sorted(U.rglob('*')) if p.is_file() and not p.is_relative_to(U/'tmp') and p!=U/'delivery_files.json'}
    save(U/'delivery_files.json',dict(nature=tag,files=info,excluded=['tmp','delivery_files.json'],valid_score_files=['cache/hai_scores.npz','cache/swat_scores.npz'],not_a_result='cache/hai_test.npz is the original zero-byte failed write if present'))
    req(all(statfile(U/k)==v for k,v in js(U/'delivery_files.json')['files'].items()),'delivery')
    req(gitguard()==sha0,'index')
    print('FINAL',len(info),sha(U/'delivery_files.json'))
if __name__=='__main__':seal()
