"""Stand-alone FORMAL-01 artifact acceptance. No test features/labels or model calls."""
from fn_base import *
def main():
    report=[];assets=js(M/'fn_assets.json');bind(TAB/'fn_assets.csv',assets['sha256'])
    with (TAB/'fn_assets.csv').open(encoding='utf-8-sig',newline='') as f:cases=list(csv.DictReader(f))
    assert len(cases)==assets['count']==12
    for d in ['hai','swat']:
        keys={}
        for role in ('A','B','T'):
            z,loc=raw(d,role);idx=loc>=67;keys[role]=(pointkeys(z,idx),pointkeys(z,loc>=63),loc[loc>=63]>=67)
            if d=='hai' and role=='T':
                assert z['row'][idx&(z['seg']==3)][0]==43268 and z['row'][(loc>=63)&(z['seg']==3)][0]==43264
            if d=='swat' and role=='T':assert z['row'][idx&(z['seg']==2)][0]==298837+67
        for row in [v for v in cases if v['dataset']==d]:
            m,s=row['method'],int(row['seed'])
            tag=slug(d,m,s);q=tag[3:]
            nf=M/f'fn_norm_{q}.json';tf=M/f'fn_blind_{q}.json';n,t=js(nf),js(tf)
            bind(nf,t['normal_sha256']);assert n['at']<t['at'] and not t['labels_read'] and n['no_test'] and not n['training']
            checkfiles(n['files']);checkfiles(t['files'])
            b=arrays(C/f'{tag}_B.npz');test=arrays(R/'scores'/f'{q}.npz');params=arrays(C/f'{tag}.npz')
            assert np.isfinite(b['score']).all() and np.isfinite(test['score']).all()
            tau=np.quantile(b['score'],.99,method='linear')
            assert params['tau']==test['tau']==tau==n['threshold']['tau']
            eq(test['flag'],test['score']>tau,'strict greater')
            assert 'label' not in b and 'label' not in test
            for split0,v in [('B',b),('T',test)]:
                for k,a in keys[split0][0].items():eq(v[k],a,'common keys')
            checks={}
            if m=='REC':
                for sp in ['A','B','T']:
                    r=arrays(C/f'{d}_{sp}_rec_{s}.npz')
                    eq(r['names'],z['names'],'channel order')
                    assert np.isfinite(r['r']).all() and (r['r']>=0).all()
                    for k,a in keys[sp][1].items():eq(r[k],a,'natural keys')
                    checks[sp+'_natural']=len(r['r'])
                    if sp!='A':
                        score=b['score'] if sp=='B' else test['score']
                        # FP32 reducing a complete positive sum, compare to FP64 within worst-case forward error.
                        v=r['r'].mean(axis=1)[keys[sp][2]]
                        assert (np.abs(v-score)<=np.finfo('f4').eps*(len(z['names'])+1)*v+np.finfo('f4').tiny).all()
                    if s!=1:
                        diag=js(M/f'fn_{d}_REC_{s}_{sp}_checks.json')
                        checks[sp+'_max_STAB_scalar_gap']=diag['max_absolute_diff']
            report.append(dict(dataset=d,method=m,seed=s,n_B=len(b['score']),n_T=len(test['score']),normal=sha(nf),blind=sha(tf),strict_gt=True,finite=True,keys_exact=True,status='PASS',**checks))
    put(M/'fn_acceptance.json',dict(at=now(),checks=report,no_training=True,no_labels=True))
    print('Accepted',len(report),'neural cells')
if __name__=='__main__':record(main)
