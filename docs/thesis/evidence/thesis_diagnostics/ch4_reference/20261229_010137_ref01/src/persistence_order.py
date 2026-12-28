"""E3 archived matching helper, restricted to S3 persistence. No spatial permutation."""
from metrics_ref import *
import importlib.util
def module():
    path=F/'src/match_ch4.py'
    req(sha(path)==js(F/'delivery_files.json')['files']['src/match_ch4.py']['sha256'],'E3 implementation')
    spec=importlib.util.spec_from_file_location('frozen_e3',path)
    mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
    return mod
def prepare_e3():
    mod=module()
    info,gate=load_F('hai');k=keys_for('hai')
    x={'test':dict(**k,p={},sat={})}
    with np.load(F/'cache/hai_normal.npz') as n:
        b=n['b'];ki=n['key'][b]
        x['B']=dict(file=ki[:,0]+1,idx=ki[:,1],time=n['time'][b],p={},sat={})
        for br in ['R','D']:
            mat=n['r' if br=='R' else 'z'][b];g=np.asarray(info['groups'][br+'_real'])
            a=n['ref_'+br+'_real']
            with np.load(F/f'cache/hai_{br}_real_levels.npz') as z:
                cur=z['local'];expected=z['e']
            v=np.column_stack([(mat[:,g==j].mean(1,dtype='f8') if br=='R' else mat[:,g==j].max(1)) for j in range(1,5)])
            for tag,m in [('test',cur),('B',v)]:
                p,e,s=[np.column_stack(arr) for arr in zip(*[tail(a[:,i],m[:,i]) for i in range(4)])]
                if tag=='test':req(np.array_equal(expected,e),'local identity')
                else:pin(e.max(1),info['thresholds'][br+'_real']['B'],'E3 B')
                x[tag]['p'][br]=p;x[tag]['sat'][br]=s
    return x,gate['events']
def align(b,keep):
    return {k:{br:val[keep] for br,val in v.items()} if isinstance(v,dict) else v[keep] for k,v in b.items()}
def execute():
    frozen();mod=module();blocks,events=prepare_e3();masks=hai_masks()
    B=mod.online(blocks['B']);B['y']=np.zeros(len(B['file']),bool)
    out=dict(summary=[],strata=[],loo=[],system=[])
    for mode,keep in masks.items():
        prior=predecessor(*(blocks['test'][k] for k in ['file','idx','time']),keep)
        test=mod.online(align(blocks['test'],keep));req(np.array_equal(test['link'],prior[keep]),'extra predecessor')
        test['y']=labels('hai')[keep].astype(bool)
        ix=np.flatnonzero(keep)
        e2=[dict(e,start=np.searchsorted(ix,e['start']),end=np.searchsorted(ix,e['end'])) for e in events]
        req(all(a['end']-a['start']==b['end']-b['start'] for a,b in zip(events,e2)),'full events')
        result=dict(summary=[],strata=[],loo=[],system=[])
        for scope in ['local_only','system_only']:
            inputs={}
            for tag,item in [('B',B),('test',test)]:
                data,active,persistent=mod.temporal_rows(item,True,'D',scope)
                inputs[tag]=data
                result['system'].extend(mod.endpoint_result('hai',item,tag,'D',scope,active,persistent))
            def decode(k):return dict(stage='P'+str(k//30+1),bin_current=(k//6)%5,bin_other=(k%6)-1)
            mm=mod.conditioned('hai',test,inputs,e2,'E3','D',scope,decode,result)
            log(mode,scope,mm['all']['delta'],mm['unsaturated']['delta'])
        for name,items in result.items():
            if mode=='FULL':
                old=[x for x in rows(F/f'e3_{name}.csv') if x['dataset']=='hai' and x['branch']=='D' and x['scope'] in ('local_only','system_only')]
                req(len(old)==len(items),name)
                for x,row in zip(old,items):
                    for key,value in row.items():
                        req(x[key]==('' if value is None else str(value)),('exact E3',key,x[key],value))
            out[name].extend(dict(mask=mode,**row) for row in items)
    for name,items in out.items():table('hai_persistence'+('' if name=='summary' else '_'+name)+'.csv',items)
    save('receipts/persistence.json',historical_cells='exact',summary=[i for i in out['summary'] if i['file']=='all'])
if __name__=='__main__':run(execute)
