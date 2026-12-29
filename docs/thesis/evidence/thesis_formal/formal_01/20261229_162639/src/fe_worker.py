"""One independent process. Preloaded raw B -> one endpoint, fully causal. No cached errors or label input."""
from fe_common import *
import platform,contextlib,gc,winreg
from threadpoolctl import threadpool_info
def rss():
    import ctypes as ct
    from ctypes.wintypes import DWORD,HANDLE,BOOL
    class PMC(ct.Structure):
        _fields_=[('cb',DWORD),('PageFaultCount',DWORD)]+[(k,ct.c_size_t) for k in ('PeakWorkingSetSize','WorkingSetSize','QuotaPeakPagedPoolUsage','QuotaPagedPoolUsage','QuotaPeakNonPagedPoolUsage','QuotaNonPagedPoolUsage','PagefileUsage','PeakPagefileUsage')]
    get=ct.WinDLL("psapi",use_last_error=True).GetProcessMemoryInfo
    get.restype=BOOL;get.argtypes=[HANDLE,ct.POINTER(PMC),DWORD]
    proc=ct.WinDLL("kernel32").GetCurrentProcess
    proc.restype=HANDLE
    v=PMC();v.cb=ct.sizeof(PMC)
    if not get(proc(),ct.byref(v),v.cb):raise ct.WinError(ct.get_last_error())
    return dict(rss=v.WorkingSetSize,peak=v.PeakWorkingSetSize)

def cpu():
    with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE,r'HARDWARE\DESCRIPTION\System\CentralProcessor\0') as h:
        return winreg.QueryValueEx(h,'ProcessorNameString')[0].strip()

def initial(d,m,device):
    # Imports and raw B feed precede the idle RSS snapshot. Never load the full B matrix here.
    global torch,fn
    feed=load(inputfile(d))
    if m!='DUAL':
        import torch
        torch.set_num_threads(1);torch.set_num_interop_threads(1)
        import fn_models as fn
        import run_lstm_ae_unified,run_usad_unified,run_gdn_unified
        from models.backbone_ae import BackboneAE
        torch.manual_seed(1)
        torch.backends.cudnn.benchmark=False
        torch.backends.cudnn.deterministic=True
        torch.use_deterministic_algorithms(True,warn_only=True)
    guard=fc.guard(P) if stage(m) else None
    assert len(feed['x'])==TOTAL
    system=dict(cpu=cpu(),logical_cpu=os.cpu_count(),OS=platform.platform(),python=platform.python_version(),numpy=np.__version__,
                torch=torch.__version__ if m!='DUAL' else NO,cuda_runtime=torch.version.cuda if device=='cuda' else NO,
                torch_threads=torch.get_num_threads() if m!='DUAL' else NO,torch_interop=torch.get_num_interop_threads() if m!='DUAL' else NO,
                threadpools=[{k:a[k] for k in ('internal_api','num_threads','version')} for a in threadpool_info()])
    gc.collect()
    idle=rss()
    gpu=device=='cuda'
    if gpu:
        assert m!='DUAL' and torch.cuda.is_available()
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    system['gpu']=torch.cuda.get_device_name() if gpu else NO
    net=None
    with np.load(modelpath(d,m),allow_pickle=False) as file:
        if m!='DUAL':
            net=fn.construct_model(d,engine(m))
            weights=net.state_dict()
            assert set(k[3:] for k in file.files if k.startswith('nn.'))==set(weights)
            for k,v in weights.items():
                x=torch.from_numpy(file['nn.'+k])
                assert x.shape==v.shape and x.dtype==v.dtype
                v.copy_(x)
            del weights,v,x
            net=net.to(device).eval()
        params={k:file[k] for k in file.files if not k.startswith('nn.')}
    assert np.array_equal(feed['names'],params['names'])
    return feed,system,idle,net,params,guard

class Online:
    def __init__(self,d,m,device,net,params,guard):
        self.d=d;self.m=m;self.device=device;self.net=net;self.arch=engine(m);self.g=guard
        def get(k):return {name[len(k)+1:]:v for name,v in params.items() if name.startswith(k+'.')}
        self.nn=get('nnsc');self.dual=get('dual');self.bg=get('bg')
        self.stage=stage(m);self.ridge=hasridge(m);self.n=len(params['names'])
        self.tau=None if m=='STAGE_ALARM' else float(params['tau'])
        if self.ridge:
            v=self.dual
            self.self_idx=v['target'][:,None]
            self.self_lag=np.asarray([1,5,10,20,30])
            self.cross_lag=np.asarray([0,1,5,10,20,30])
            src=v['cross_sources']
            assert (src[:,0]>=0).all()
            # Zero-weight padding uses other-channel indices only.
            self.cross_idx=np.where(src<0,src[:,:1],src)[:,:,None]
            assert (self.cross_idx[:,:,0]!=self.self_idx).all()
            self.nridge=len(self.self_idx)
        if self.stage:
            self.params=guard.Params(*(self.bg[k] for k in ['c','upper','edge']))
            self.stream=guard.Streaming(self.params)
            if m=='STAGE':
                # Validate sortedness once. Keep columns contiguous for binary search.
                ref=np.asfortranarray(self.bg['ref']);self.bg['ref']=ref;params['bg.ref']=ref
                assert all(np.all(col[1:]>=col[:-1]) for col in ref.T)
                self.ref_cols=tuple(ref.T);self.nref=float(len(ref)+1)
        self.reset()
    def reset(self):
        self.i=0
        if self.net is not None:self.window=np.zeros((64,self.n),dtype=np.float32)
        if self.ridge:self.h=np.zeros((31,self.n),dtype=np.float64)
        if self.stage:self.stream.reset()
        if self.m=='GDN':
            self.cs=np.zeros(self.n,dtype=np.float64)
            self.past=np.zeros((4,self.n),dtype=np.float64)
            self.net.learned_graph=None
    def state_bytes(self):
        # Only the numeric buffers carried across observations, not transient workspaces.
        count=8 # integer clock
        if self.net is not None:count+=self.window.nbytes
        if self.ridge:count+=self.h.nbytes
        if self.stage:
            s=self.stream
            count+=sum(v.nbytes for v in [*s.m,*s.window,s.h,s.lower,s.upper,s.back,s.strength])
        if self.m=='GDN':
            count+=self.cs.nbytes+self.past.nbytes
        return count
    def ridge_raw(self,x,i):
        v=self.dual
        z=x.astype(np.float32) if self.d=='swat' else x
        self.h[1:]=self.h[:-1]
        self.h[0]=(z-v['mean'])/v['scale']
        if i<30:return None
        aa=self.h[self.self_lag,self.self_idx]
        cc=self.h[self.cross_lag,self.cross_idx].reshape(self.nridge,-1)
        a=(aa[:,None,:]@v['self_w'][:,:,None]).reshape(-1)+v['self_b']
        c=(cc[:,None,:]@v['cross_w'][:,:,None]).reshape(-1)+v['cross_b']
        return np.abs(a-c)
    def netcall(self):
        w=torch.from_numpy(self.window[None]).to(self.device)
        return fn.forward(self.net,self.arch,w)
    def step(self,x):
        i=self.i;self.i+=1
        if self.ridge:
            dis=self.ridge_raw(x,i)
            if self.m=='DUAL':
                if i<30:return None
                val=float(np.maximum(0.,(dis-self.dual['s3_med'])/self.dual['s3_scale']).max())
                return val,val>self.tau
        z=fn.standardize(self.d,self.arch,self.nn,x)
        if self.m=='GDN' and i>=64:
            pred=self.netcall()[0].cpu().numpy()
        self.window[:-1]=self.window[1:]
        self.window[-1]=z
        if self.m=='GDN':
            if i<64:return None
            e=np.abs(pred-z).astype(np.float64)
            self.cs+=(e-self.nn['median'])/(np.abs(self.nn['iqr'])+.01)
            k=(i-64)%4
            diff=self.cs-self.past[k]
            self.past[k]=self.cs
            if i<67:return None
            val=float((diff/4.).max())
        else:
            if i<63:return None
            out=self.netcall()
            if self.stage:
                r=out.cpu().numpy().astype(np.float64)
                g=self.g;b=self.bg;t=self.dual['target'];u=b['group']
                raw=g.aggregate(g.pack(r,dis[None],b['mu'],t,u),t,u)[0]
                adjusted=self.stream.step(raw)
                yr=g.routes(adjusted[None])[0]
                if self.m=='STAGE_ALARM':return None,bool((yr>b['cuts']).any())
                # Same left insertion, +1 and maximum as guard.assess.
                rank=max(np.searchsorted(ref,x0,side='left') for ref,x0 in zip(self.ref_cols,yr))
                val=float(-np.log10((self.nref-rank)/self.nref))
            elif self.m=='REC':val=float(out.mean(1).item())
            else:val=float(out.item())
        return val,val>self.tau

def worker(d,m,device):
    corecheck();assert (d,m,device) in allpaths()
    dest=unit(d,m,device)
    assert not dest.exists()
    meta=js(receipt(d,m));start=time0()
    # Packaging and all file/hash reads precede launch. Parent verifies files before and after.
    feed,hw,idle,net,params,guard=initial(d,m,device)
    gpu=device=='cuda'
    stepper=Online(d,m,device,net,params,guard)
    count=sum(p.numel() for p in net.parameters() if p.requires_grad) if net is not None else 0
    assert count==meta['trainable_params']
    if gpu:torch.cuda.synchronize()
    loaded=rss()
    wall=np.zeros((ROUNDS,N),dtype=np.int64)
    scores=np.zeros((ROUNDS,N),dtype=np.float64) if m!='STAGE_ALARM' else None
    flags=np.zeros((ROUNDS,N),dtype=bool)
    x=feed['x'];intervals=[]
    for rep in range(ROUNDS):
        stepper.reset()
        ctx=contextlib.nullcontext() if net is None else torch.inference_mode()
        with ctx:
            for i in range(BURN+PRE):
                value=stepper.step(x[i])
                if i>=BURN:assert value is not None
            if gpu:torch.cuda.synchronize()
            dynamic=stepper.state_bytes()
            tick=time.perf_counter_ns
            for j in range(N):
                index=BURN+PRE+j
                if gpu:torch.cuda.synchronize()
                t0=tick()
                value,flag=stepper.step(x[index])
                if gpu:torch.cuda.synchronize()
                wall[rep,j]=tick()-t0
                flags[rep,j]=flag
                if scores is not None:scores[rep,j]=value
                if j<32:dynamic=max(dynamic,stepper.state_bytes())
            assert stepper.i==TOTAL
        intervals.append(dict(round=rep+1,**show(wall[rep]),alarm_count=int(flags[rep].sum()),state_bytes=dynamic,**rss()))
    final=rss()
    alloc=int(torch.cuda.max_memory_allocated()) if gpu else NO
    reserved=int(torch.cuda.max_memory_reserved()) if gpu else NO
    assert all(np.array_equal(flags[0],q) for q in flags)
    if scores is not None:assert np.isfinite(scores).all() and all(np.array_equal(scores[0],q) for q in scores)
    if gpu:assert reserved>=alloc>0
    path=E/(key(d,m,device)+'_runs.npz')
    raw=dict(latency_ns=wall,alarm=flags)
    if scores is not None:raw['score']=scores
    savef(path,**raw)
    tot=meta['totals']
    results=dict(nature=TAG,run_id=ID,dataset=d,method=m,seed=1,device=device,batch=1,warmup=PRE,timed=N,rounds=ROUNDS,
        path='RIDGE_CPU' if m=='DUAL' else ('CPU_prepost_GPU_net' if gpu else 'CPU_only'),**show(wall),
        trainable_params=count,neural_bytes=tot['neural']['bytes'],ridge_coefficients=meta['ridge_coefficients'],ridge_padding=meta['ridge_padding'],
        ridge_with_padding_bytes=tot['ridge']['bytes'],stats_count=tot['stats']['count'],stats_bytes=tot['stats']['bytes'],
        reference_bytes=tot['reference']['bytes'],mapping_bytes=tot['mapping']['bytes'],inference_bytes=meta['inference_bytes'],
        state_bytes=max(r['state_bytes'] for r in intervals),idle_rss_bytes=idle['rss'],peak_before_load_bytes=idle['peak'],
        loaded_rss_bytes=loaded['rss'],peak_rss_bytes=final['peak'],rss_increment_bytes=final['peak']-idle['rss'],
        peak_change_bytes=final['peak']-idle['peak'],gpu_allocated_bytes=alloc,gpu_reserved_bytes=reserved)
    dump(dest,dict(start=start,end=time0(),pid=os.getpid(),hardware=hw,measurements=results,rounds=intervals,exact_repeat=True,
                   record=rel(path),record_hash=sha(path),payload=sha(modelpath(d,m)),runner=sha(Path(__file__)),input=sha(inputfile(d))))
    print(d,m,device,'mean_ms',results['mean_ms'],'peak_bytes',final['peak'],'repeat PASS',flush=True)
if __name__=='__main__':worker(*sys.argv[1:])
