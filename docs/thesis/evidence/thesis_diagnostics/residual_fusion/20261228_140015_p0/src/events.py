from common import *
from collections import Counter
from decimal import Decimal

def event_tables(d):
    hai=d=='hai'
    canon=event_map(d)
    key=(lambda r:(r['file'],r['event_id'])) if hai else (lambda r:(r['event_id'],r['start'],r['end']))
    t=index_by(rows(B/f'{d}_event_metrics.csv'),key)
    old=index_by(rows(unif(d)/('event_metrics_50.csv' if hai else 'event_metrics_36.csv')),key)
    require(t.keys()==old.keys()==canon.keys() and len(t)==(50 if hai else 36),'official ID and boundary sets')
    byid=index_by(canon,lambda k:k[1] if hai else k[0])
    def k6(r):
        if hai:return key(r)
        ev=Decimal(r['event_id']);require(ev==int(ev),'invalid event ID')
        return byid[str(int(ev))]
    v=index_by(rows(V/f'events_{d}.csv'),k6)
    require(v.keys()==t.keys(),'v6 canonical key coverage')
    result=[]
    for k in canon:
        e,x,y,o=canon[k],t[k],v[k],old[k]
        n=int(x['common_point_count'])
        require(n==int(o['common_point_count'])==int(y['point_count']) and n>0,'event support '+str(k))
        if hai:require(int(e['end_index_inclusive'])-max(63,int(e['start_index']))+1==n,'event boundary '+str(k))
        rate={'RAW_REC':x['rec_hit_rate'],'RAW_S3':x['dual_hit_rate'],'REC_PLUS_S3':x['tail_fusion_hit_rate'],'RAW_S2':y['S2_hit_rate']}
        require(all(0<=float(vv)<=1 for vv in rate.values()),'event range')
        for a,b in [(o['rec_hit_rate'],rate['RAW_REC']),(o['dual_hit_rate'],rate['RAW_S3']),(y['S3_hit_rate'],rate['RAW_S3'])]:
            require(abs(float(a)-float(b))<=1e-15 and (float(a)>=.1)==(float(b)>=.1),'serialized rate mismatch '+str(k))
        counts={'REC_PLUS_S3':int(x['tail_alarm_count'])} if hai else {}
        if hai:require(counts['REC_PLUS_S3']/n==float(rate['REC_PLUS_S3']),'tail count mismatch')
        info=dict(dataset=DATA[d],file=e['file'] if hai else 'SWaT_Dataset_Attack_v0.xlsx',event_id=x['event_id'],
                  start=e['start'] if hai else e['canonical_start'],end_inclusive=e['end'] if hai else e['canonical_end'],
                  start_index=e.get('start_index'),end_index_inclusive=e.get('end_index_inclusive'),valid_count=n)
        result.append((info,rate,counts))
    return result

def pair(info,a,b,rates,counts,source,stage):
    n=info['valid_count']
    def outcome(name):return hit(counts[name],n) if name in counts else Decimal(str(rates[name]))>=Decimal('0.10')
    left,right=outcome(a),outcome(b)
    return dict(**info,stage=stage,source=source,base=a,comparison=b,base_alarms=counts.get(a),comparison_alarms=counts.get(b),
        base_rate=rates[a],comparison_rate=rates[b],delta_rate=float(rates[b])-float(rates[a]),base_hit=left,comparison_hit=right,category=classify(left,right))

def summarize_pairs(items,expected):
    result=dict(Counter(x['category'] for x in items))
    for name in ['BOTH_HIT','GAIN','LOSS','BOTH_MISS']:result.setdefault(name,0)
    left=sum(x['base_hit'] for x in items);right=sum(x['comparison_hit'] for x in items)
    require(sum(result.values())==len(items) and result['BOTH_HIT']+result['GAIN']==right and result['BOTH_HIT']+result['LOSS']==left and right-left==result['GAIN']-result['LOSS'] and (left,right)==expected,'event reconciliation')
    return dict(**result,base_hits=left,comparison_hits=right,net=right-left,changed=[x for x in items if x['category'] in ('GAIN','LOSS')])

def main():
    initial=jread(RUN/'snapshots/01_sources.json')
    require(all(x['identical'] for x in initial['source_comparison'].values()) and all(initial['a2_links'].values()) and all(initial['publication'].values()),'version conflict')
    log('events.py','HAI21 before SWaT')
    sums=jread(B/'innovation3b_summary.json')['event_hit_010']
    vm=rows(V/'metrics_main.csv')
    allitems=[];res={}
    for d,ds in DATA.items():
        events=event_tables(d)
        counts=dict(RAW_REC=sums[ds]['REC'],RAW_S3=sums[ds]['DUAL'],REC_PLUS_S3=sums[ds]['TAIL_FUSION'],RAW_S2=int(next(x['event_hit_count'] for x in vm if x['dataset']==d and x['score']=='S2')))
        res[ds]={}
        for a,b in [('RAW_REC','REC_PLUS_S3'),('RAW_REC','RAW_S3'),('RAW_S2','RAW_S3')]:
            items=[]
            for i,r,c in events:
                if a=='RAW_S2':
                    y=next(y for y in rows(V/f'events_{d}.csv') if (y['event_id']==i['event_id'] and y['file']==i['file'] if d=='hai' else int(float(y['event_id']))==int(i['event_id'])))
                    r=dict(r,RAW_S3=y['S3_hit_rate'])
                items.append(pair(i,a,b,r,c,'v6.events' if a=='RAW_S2' else '3B.event_metrics','EVENT_TABLE_ONLY'))
            info=res[ds][a+'->'+b]=summarize_pairs(items,(counts[a],counts[b]))
            print(ds,a,b,[(x['event_id'],x['base_rate'],x['comparison_rate'],x['category']) for x in info['changed']],{k:v for k,v in info.items() if k!='changed'})
            allitems+=items
        dump('snapshots/02_events_'+d+'.json',dict(status='COMPLETED',utc=now(),source='EVENT_TABLE_ONLY',result=res[ds],key='file+ID' if d=='hai' else 'canonical ID+closed boundaries; v6 joined through unique ID'))
    table('event_pairs.csv',allitems)
    dump('snapshots/02_event_check.json',dict(status='COMPLETED',utc=now(),pairs_sha256=sha(RUN/'event_pairs.csv'),result=res,precision='exact original CSV tokens; 1e-15 only for text reserialization between event sources, hit booleans must agree; no inverted counts'))
    log('EVENT_TABLE_ONLY saved',len(allitems))
if __name__=='__main__':main()
