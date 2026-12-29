"""Independent readback of keyed scores and ledgers. No parameter estimation."""
from fm import *
from f_eval_v2 import truth,needed,cells
from fractions import Fraction
from sklearn.metrics import average_precision_score,roc_auc_score
from collections import defaultdict
def eq(raw,k,v):
    assert str(raw[k])==str(v),(raw.get('method'),k,raw[k],str(v))
def check_events(q,kk,y,flag):
    t=[r for r in q if r['event_type']=='official']
    for e in q:
        i,j=np.searchsorted(kk['sec'],[int(e['onset']),int(e['offset'])+1])
        eq(e,'start',i);eq(e,'stop',j);eq(e,'n',j-i)
        n=int(j-i);cnt=int(flag[i:j].sum());k=int(flag[(i+j)//2:j].sum())
        eq(e,'alarms',cnt);eq(e,'hit',10*cnt>=n if n else 'NA')
        eq(e,'coverage',cnt/n if n else 'NA')
        eq(e,'second_alarms',k);eq(e,'second_n',(n+1)//2)
        eq(e,'second_coverage',k/((n+1)//2) if n else 'NA')
        eq(e,'first_delay_s',int(kk['sec'][i+np.argmax(flag[i:j])])-int(e['onset']) if cnt else 'NA')
        lo=max(i-n,0)
        if n:
            resets=np.flatnonzero((np.diff(kk['sec'][lo:i+1])!=1)|(np.diff(kk['seg'][lo:i+1])!=0)|y[lo:i])
            if len(resets):lo+=int(resets[-1])+1
        eq(e,'pre_n',i-lo)
        if lo==i:
            for k in ['pre_rate','pre_last','pre_all','cross_boundary']:eq(e,k,'NA')
        else:
            eq(e,'pre_alarms',int(flag[lo:i].sum()))
            eq(e,'pre_rate',float(flag[lo:i].mean()))
            eq(e,'pre_last',bool(flag[i-1]));eq(e,'cross_boundary',bool(flag[i-1] and flag[i]));eq(e,'pre_all',bool(flag[lo:i].all()))
    return t
def totals(m,t,y,flag,z=None):
    ids={e['event_id'] for e in t if e['hit']=='True'}
    assert len(ids)==int(m['hits']) and set(m['hit_ids'].split())==ids
    assert len(t)==int(m['total_events']) and len(set(m['missed_ids'].split()))+len(ids)==int(m['valid_events'])
    for k,a,b in [('coverage','alarms','n'),('second_coverage','second_alarms','second_n')]:
        parts=[Fraction(int(v[a]),int(v[b])) for v in t if int(v[b])]
        eq(m,k,float(sum(parts)/len(parts)))
    counts=np.bincount(y.astype(np.int64)*2+flag.astype(np.int64),minlength=4)
    tn,fp,fn,tp=map(int,counts)
    for k,w in [('n',len(y)),('TP',tp),('TN',tn),('FP',fp),('FN',fn),('F1',2*tp/(2*tp+fp+fn)),('FPR',fp/(tn+fp)),('recall',tp/(tp+fn)),('precision',tp/(tp+fp) if tp+fp else 'NA')]:eq(m,k,w)
    if z is not None:
        eq(m,'AP',float(average_precision_score(y,z)));eq(m,'AUROC',float(roc_auc_score(y,z)))
def check(d):
    y,kk,ev=truth(d)
    all_ev=defaultdict(list)
    for r in rows(tb/'events.csv')+rows(tb/'fixed_events.csv'):
        if r['dataset']==d:all_ev[r['method'],r['seed']].append(r)
    if d=='swat':
        rm=needed(ev,event_type='official',event_id='28')
        keep=~((kk['sec']>=rm['onset'])&(kk['sec']<=rm['offset']))
        assert (~keep).sum()==34209
    fixed=load(cache/f'{d}_fixed.npz')
    fixed['j']=fixed['j'].any(1)
    assert (fixed['stage']==(fixed['r_only']|fixed['j_only']|fixed['both'])).all()
    assert np.array_equal(fixed['j'],fixed['j_only']|fixed['both'])
    assert np.array_equal(fixed['r'],fixed['r_only']|fixed['both'])
    assert np.array_equal(fixed['protection'],fixed['stage']&~fixed['live'])
    nm=0;ne=0;npairs=0;allflags={};checks=[]
    for m in rows(tb/'metrics.csv')+[r for r in rows(tb/'locked.csv') if r['mask']=='ALL']:
        if m['dataset']!=d:continue
        name=m['method'];seed=m['seed'];lock='AP' not in m
        if lock:
            f=fixed[name];s=None
        else:
            p=sc/f'{d}_{name}_{seed}.npz'
            assert sha(p)==m['score_sha256']
            data=load(p);s=data['score'];f=data['flag']
            assert s.shape==f.shape==y.shape and np.isfinite(s).all() and np.array_equal(f,s>data['tau'])
            fc.same_keys(tuple(kk.values()),tuple(data[k] for k in kk))
            if name.startswith('STAGE'):
                key='STAGE' if '_Q' in name else name
                bp=cache/f'{d}_{key}_{seed}_B.npz'
                if bp.is_file():
                    bb=load(bp)
                    raw=load(cache/f'{d}_B_keys.npz')
                    hot=raw['local']>=67;ix=hot[raw['local']>=63]
                    fc.same_keys(tuple(bb[k][ix] for k in kk),tuple(raw[k][hot] for k in kk))
                    bv=bb['score'][ix]
                else:
                    assert seed!='1' and name in rep[2:]
                    import fs
                    fs.g=fc.guard(P)
                    q=fs.fitted(cache/f'{d}_{key}_{seed}_fit.npz',name)
                    u,w,mask=fs.fetch(d,'B',int(seed))
                    bv=fc.score_stage(fs.g,w if name=='STAGE_S2' else u,q)[0][mask]
                    del u,w
            elif name in dual:
                work=load(cache/f'fd_{d}_B_natural.npz',[name,'row','sec','seg'])
                raw=load(cache/f'{d}_B_keys.npz')
                hot=raw['local']>=67;ix=hot[raw['local']>=30]
                fc.same_keys(tuple(work[k][ix] for k in kk),tuple(raw[k][hot] for k in kk))
                bv=work[name][ix]
            else:
                b=load(cache/f'fn_{d}_{name}_{seed}_B.npz')
                raw=load(cache/f'{d}_B_keys.npz');hot=raw['local']>=67
                fc.same_keys(tuple(b[k] for k in kk),tuple(raw[k][hot] for k in kk))
                bv=b['score']
            quant={'STAGE_Q985':.985,'STAGE_Q995':.995}.get(name,.99)
            cut=float(np.quantile(bv,quant,method='linear'))
            eq(m,'tau',cut);eq(m,'b_gt',int((bv>cut).sum()));eq(m,'b_eq',int((bv==cut).sum()));eq(m,'n_b',len(bv))
            th=needed(rows(tb/'thresholds.csv'),dataset=d,method=name,seed=seed)
            eq(th,'b_max',float(bv.max()));eq(th,'b_max_count',int((bv==bv.max()).sum()))
            checks.append(dict(nature=TAG,dataset=d,method=name,seed=seed,score_sha256=sha(p),tau_exact=True,common_B=True,common_T=True,strict=True))
        allflags[name,seed]=f
        led=all_ev[name,seed];q=check_events(led,kk,y,f)
        assert len(led)==(50 if d=='hai' else 71)
        ne+=len(led);totals(m,q,y,f,s);nm+=1
        if d=='swat':
            alt=needed(rows(tb/('locked.csv' if lock else 'swat_no28.csv')),dataset=d,seed=seed,method=name,mask='NO28')
            totals(alt,[r for r in q if r['event_id']!='28'],y[keep],f[keep],None if lock else s[keep]);nm+=1
    for stem in ['baseline_pairs','ch3_pairs','ch4_pairs','locked_pairs','seed_pairs']:
        for r in rows(tb/(stem+'.csv')):
            if r['dataset']!=d:continue
            h=r['seed'];a,b=[allflags[r[k],h] for k in ['left','right']]
            sel=keep if r['mask']=='NO28' else np.ones(len(y),bool)
            for act,v in [('added',a&~b),('removed',b&~a)]:
                eq(r,act+'_TP',int((sel&v&y).sum()));eq(r,act+'_FP',int((sel&v&~y).sum()))
            new=set();lost=set()
            for e in ev:
                if e['event_type']!='official' or (r['mask']=='NO28' and e['event_id']=='28'):continue
                u=slice(e['start'],e['stop']);x,z=[bool(e['n'] and 10*f[u].sum()>=e['n']) for f in (a,b)]
                if x and not z:new.add(e['event_id'])
                if z and not x:lost.add(e['event_id'])
            assert set(r['new_ids'].split())==new and set(r['lost_ids'].split())==lost
            npairs+=1
    assert len(checks)==31
    print('exact check',d,nm,ne,npairs,flush=True)
    return checks,dict(rows=nm,ledger=ne,contrasts=npairs,AP_AUROC_exact=True,all_alarms=True,event_prechecks=True)

def run():
    idx=check_git()
    cfg=proto();validate(cfg['inputs'])
    checked=[];details={}
    for phase in ['P0','P1']:
        validate(js(mn/f'{phase}_blind.json')['files'])
        for d in dslist:validate(js(mn/f'{phase}_{d}_evaluated.json')['files'])
    for dd in dslist:
        for z in ['A','B','T']:
            k=load(cache/f'{dd}_{z}_keys.npz')
            assert np.all(np.diff(k['sec'])>0) and len(k['sec'])==len(set(zip(k['seg'],k['row'])))
            t=np.flatnonzero(k['local']==0)
            for s,e in zip(t,[*t[1:],len(k['seg'])]):
                for a in ['sec','local','row']:assert (np.diff(k[a][s:e])==1).all()
            if z=='T':
                if dd=='hai':assert k['row'][t[2]+67]==43268
                else:assert k['row'][t[1]]==298837
        for plan in mn.glob(dd+'_stage_s*_plan.json'):
            validate(js(plan)['pins'])
            lock=plan.with_name(plan.name.replace('_plan','_lock'))
            validate(js(lock)['files'])
            scores=js(plan.with_name(plan.name.replace('_plan','_scores')))
            validate(scores['results']);validate(scores['test_inputs'])
            if 'w16' in plan.name:assert scores['exact']['STAGE']['W16_common_exact']
        c,rep0=check(dd);checked.extend(c);details[dd]=rep0
    assert len(checked)==62 and len(rows(tb/'main.csv'))==12
    assert len(rows(tb/'seeds.csv'))==45 and len(rows(tb/'sensitivity.csv'))==15
    assert idx==check_git()
    tab(tb/'readback.csv',checked)
    dump(mn/'readback.json',dict(at=time0(),checks=details,full_precision=True,thresholds=62,inputs_verified=len(cfg['inputs']),index_unchanged=idx,scope='Read normal/calibration, scores, keys, raw labels, independently recount all official events, subgroup and prewindows, confusion, AUROC/AP, treatment contrasts including NO28.',result='PASS'))
if __name__=='__main__':execute(run)
