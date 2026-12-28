from refcommon import *
def start():
    guard();kind=sys.argv[1]
    if kind=='tests':
        phase=sys.argv[2]
        r=subprocess.run([sys.executable,'-B','-m','pytest','-q','-p','no:cacheprovider','tests'],cwd=D,text=True,encoding='utf8',capture_output=True)
        log((r.stdout+r.stderr)[-1800:])
        save('receipts/'+(phase if r.returncode==0 else 'failed_'+str(time.time_ns()))+'.json',code=r.returncode,output=r.stdout+r.stderr,files={p.name:sha(p) for p in (D/'tests').glob('*.py')})
        req(r.returncode==0,'test failure');return
    if kind=='hai':
        import hai_overlap
        data=hai_overlap.prepare()
    elif kind=='swat':
        import swat_attr
        data=swat_attr.prepare()
    elif kind=='baseline':
        import baselines
        methods,details=baselines.prepare()
        data=dict(details=details,methods={})
        for name,m in methods.items():
            q={k:m[k] for k in ['score','valid','clean','state_clean']}
            freeze_np(name+'.npz',**q)
            data['methods'][name]=dict(expected=m['expected'],threshold=m['threshold'],hashes={k:meta(v) for k,v in q.items()})
        log('bound',list(methods),{k:v.get('reason') for k,v in details.items()})
    elif kind in ['hai_labels','attribution']:
        if kind=='hai_labels':
            import hai_overlap
            data=hai_overlap.evaluate(labels('hai'))
        else:
            import swat_attr
            data=swat_attr.evaluate(labels('swat'))
    else:raise ValueError(kind)
    save('receipts/'+kind+'.json',result=data)
    log(kind,'complete',list(data))
if __name__=='__main__':run(start)
