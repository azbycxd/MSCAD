"""Acceptance suite for the archived, completed FORMAL-01 run; no scoring or training."""
from pathlib import Path
import sys,unittest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from fm import *
from f_eval_v2 import needed
class Acceptance(unittest.TestCase):
    def test_protocol(self):
        a=proto();self.assertEqual(a['P0'],p0);self.assertEqual(a['common'],67)
        self.assertFalse(a['P1']['cartesian']);self.assertTrue(a['strict'])
        self.assertEqual(a['P1']['seeds'],[1,42,43])
    def test_blind_seals(self):
        for phase in ['P0','P1']:
            z=js(mn/(phase+'_blind.json'));self.assertFalse(z['label_access'])
            self.assertEqual(len([k for k in z['files'] if '/scores/' in k]),34 if phase=='P0' else 28)
            for d in dslist:
                self.assertLess(z['at'],js(mn/f'{phase}_{d}_evaluated.json')['at'])
    def test_natural(self):
        for d in dslist:
            x=load(cache/f'{d}_T_keys.npz')
            self.assertEqual(sum(int(u) for u in [np.sum(x['local']>=67)]),fc.expected_counts(d)['T_common'])
            self.assertEqual(int((x['local']==0).sum()),5 if d=='hai' else 2)
            if d=='hai':
                for loc,row in [(0,43201),(63,43264),(67,43268)]:self.assertEqual(x['row'][(x['seg']==3)&(x['local']==loc)].item(),row)
            else:
                self.assertEqual(np.max(np.diff(x['sec'])),82)
                self.assertEqual(x['row'][(x['seg']==2)&(x['local']==0)].item(),298837)
    def test_dual_and_neural(self):
        self.assertEqual(js(mn/'fd_readback.json')['status'],'PASS')
        self.assertEqual(len(js(mn/'fn_acceptance.json')['checks']),12)
        a=rows(tb/'asset_inventory.csv')
        self.assertEqual(len(a),62)
        self.assertTrue(all(x['supplementary_training']=='False' for x in a))
    def test_ablation_identity(self):
        for d in dslist:
            s=js(mn/f'{d}_stage_s1_lock.json')['checks']
            self.assertTrue(s['STAGE']['same_d_S2_exact'] and s['STAGE_S2']['rec_identical'])
            self.assertTrue(js(mn/f'{d}_stage_s1_scores.json')['exact']['STAGE_S2']['rec_identical'])
            self.assertTrue(js(mn/f'{d}_STAGE_1_pass.json')['A_B_T_compact_exact'])
            self.assertTrue(js(mn/f'{d}_stage_s1_w16_scores.json')['exact']['STAGE']['W16_common_exact'])
    def test_variation_and_w(self):
        self.assertEqual(len(rows(tb/'sensitivity.csv')),15)
        for w in [8,16,32]:
            b=(H/'src/guard.py').read_bytes().replace(b'\nW = 16\n',f'\nW = {w}\n'.encode())
            self.assertEqual(b,(R/'src'/f'fguard_w{w}.py').read_bytes())
        for d in dslist:
            z=load(sc/f'{d}_STAGE_1.npz')
            for q in [985,995]:
                v=load(sc/f'{d}_STAGE_Q{q}_1.npz')
                self.assertTrue(np.array_equal(z['score'],v['score']))
                self.assertTrue(np.array_equal(v['flag'],v['score']>v['tau']))
    def test_official(self):
        y=rows(tb/'events.csv')
        for d in dslist:
            a=[x for x in y if x['method']=='STAGE' and x['seed']=='1' and x['dataset']==d and x['event_type']=='official']
            if d=='hai':self.assertEqual(sum(v['high19']=='True' for v in a),19)
            else:
                self.assertEqual(len(a),36)
                self.assertEqual(len([r for r in y if r['method']=='STAGE' and r['seed']=='1' and r['dataset']==d and r['event_type']!='official']),35)
                ev=lambda n:needed(a,event_id=n)
                self.assertEqual(int(ev(10)['offset']),int(ev(11)['onset']))
                self.assertEqual(int(ev(27)['offset'])+1,int(ev(28)['onset']))
                self.assertEqual(int(ev(28)['n']),34209)
    def test_subsets(self):
        y=rows(tb/'events.csv')
        for r in rows(tb/'secondary_events.csv'):
            a=[w for w in y if all(w[k]==r[k] for k in ['dataset','method','seed']) and ((w['high19']=='True') if r['dataset']=='hai' else (w['event_type']!='official'))]
            self.assertEqual(len(a),int(r['total_events']))
            self.assertEqual(sum(w['hit']=='True' for w in a),int(r['hits']))
            self.assertEqual({w['event_id'] for w in a if w['hit']=='True'},set(r['hit_ids'].split()))
    def test_primary_no28(self):
        allrows=rows(tb/'metrics.csv')
        for v in rows(tb/'swat_no28.csv'):
            u=needed(allrows,dataset='swat',method=v['method'],seed=v['seed'])
            self.assertEqual(int(u['n'])-int(v['n']),34209)
            for k in ['FP','TN','score_sha256','tau']:self.assertEqual(u[k],v[k])
        self.assertEqual(len(rows(tb/'swat_no28.csv')),31)
    def test_timing(self):
        a=js(mn/'fe_summary.json')
        self.assertEqual((a['processes'],a['rounds'],a['n_totals']),(26,130,130000))
        validate(a['outputs'])
        for row in rows(tb/'efficiency.csv')+rows(tb/'fe_alarm.csv'):
            self.assertEqual([int(row[k]) for k in ['batch','warmup','timed','rounds']],[1,100,1000,5])
            if row['device']=='cpu':self.assertEqual(row['gpu_allocated_bytes'],'NA')
    def test_readback(self):
        self.assertEqual(len(rows(tb/'readback.csv')),62)
        self.assertEqual(js(mn/'readback.json')['result'],'PASS')
        self.assertEqual(check_git(),proto()['git_index'])
if __name__=='__main__':
    import io
    o=io.StringIO()
    result=unittest.TextTestRunner(stream=o,verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(Acceptance))
    print(o.getvalue());target=R/'logs'/('accept_'+str(time.time_ns())+'.txt')
    text(target,o.getvalue())
    if not result.wasSuccessful():sys.exit(1)
