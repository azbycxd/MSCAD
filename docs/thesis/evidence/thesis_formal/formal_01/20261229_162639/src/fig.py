"""Three predeclared figure groups, full data kept locally. No model or tuning."""
from fm import *
from f_eval_v2 import truth,needed
from sklearn.metrics import precision_recall_curve
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager as fonts, colors
from matplotlib.ticker import PercentFormatter
import shutil
figdir=R/'figures'
font=Path('C:/Windows/Fonts/msyh.ttc')
fonts.fontManager.addfont(str(font))
plt.rcParams.update({'font.family':fonts.FontProperties(fname=font).get_name(),'axes.unicode_minus':False,'font.size':10,'pdf.fonttype':42,'svg.fonttype':'path','axes.spines.right':False,'axes.spines.top':False,'axes.labelcolor':'#263B52','text.color':'#182F46','xtick.color':'#516074','ytick.color':'#354961','axes.edgecolor':'#afbfcb','axes.linewidth':.65,'path.simplify':False})
palette=dict(zip(main,['#8173a4','#769aac','#cf9227','#3471b7','#098a83','#cc4539']))
dslabel={'hai':'HAI 21.03','swat':'SWaT 2015'}
def heading(f,s,sub):
    f.text(.06,.958,s,ha='left',va='top',fontsize=16,weight='bold')
    f.text(.06,.894,sub,ha='left',va='top',fontsize=10,color='#455d72')
def export(f,k):
    for ext in ('svg','pdf','png'):
        dest=figdir/(k+'.'+ext)
        assert not dest.exists()
        f.savefig(dest,dpi=170,facecolor='white')
    plt.close(f)
def pr():
    book=rows(tb/'main.csv');f,axs=plt.subplots(1,2,figsize=(12.5,6.1))
    heading(f,'共同评价端点的精确率与召回率','种子 1   /   图例括号内为 AP。圆点表示各方法在正常 B 共同端点上按 q99 定阈后的运行点。')
    f.subplots_adjust(left=.073,right=.977,bottom=.23,top=.754,wspace=.19)
    view=[];full={}
    for d,ax in zip(dslist,axs):
        y,kk,_=truth(d)
        ax.set_title(f'{dslabel[d]}    ·    {len(y):,} 个端点',loc='left',pad=12,fontsize=12)
        for name in main:
            m=needed(book,dataset=d,method=name)
            path=sc/f'{d}_{name}_1.npz'
            assert sha(path)==m['score_sha256']
            z=load(path);fc.same_keys(tuple(z[k] for k in kk),tuple(kk.values()))
            pp,rr,cut=precision_recall_curve(y,z['score'])
            assert abs(float(-np.sum(np.diff(rr)*pp[:-1]))-float(m['AP']))<1e-12
            slug=d+'_'+name
            full[slug+'_precision']=pp;full[slug+'_recall']=rr;full[slug+'_threshold']=cut
            # Keep first, last and extrema of each display bin. Exact ties and all AP values use raw scores.
            group=np.floor(rr*750).astype(int);change=np.r_[0,np.flatnonzero(np.diff(group)!=0)+1,len(rr)]
            take=[]
            for a,b in zip(change,change[1:]):
                take.extend((a,a+np.argmin(pp[a:b]),a+np.argmax(pp[a:b]),b-1))
            ix=np.unique(take)
            ax.plot(rr[ix],pp[ix],label=f"{name} ({float(m['AP']):.3f})",color=palette[name],lw=1.95 if name=='STAGE' else 1.2)
            ax.scatter(float(m['recall']),float(m['precision']),s=36,c=palette[name],edgecolors='white',lw=.8,zorder=10)
            view.extend(dict(dataset=d,method=name,seed=1,sequence=int(i),precision=pp[i],recall=rr[i]) for i in ix)
        ax.set(xlim=(-.01,1.01),ylim=(-.012,1.015),xlabel='召回率',ylabel='精确率')
        ax.grid(color='#e2e9ef',lw=.6);ax.set_axisbelow(True)
        ax.legend(loc='upper center',bbox_to_anchor=(.5,-.154),frameon=False,ncol=3,fontsize=8.9,columnspacing=1.12,handlelength=1.6)
    with (figdir/'pr_raw.npz').open('xb') as s:np.savez_compressed(s,**full)
    tab(figdir/'pr_display.csv',view)
    export(f,'01_precision_recall')
def eventsplot():
    events=rows(tb/'P0_events.csv');rr=[]
    f,axs=plt.subplots(2,1,figsize=(13.5,7.9))
    heading(f,'各次攻击的报警覆盖率','种子 1   /   正常 B 的 q99   /   每格为事件内的报警点占比。黑点标出达到 10% 命中线的事件。')
    f.subplots_adjust(left=.1,right=.975,top=.785,bottom=.16,hspace=.79)
    cmap=colors.LinearSegmentedColormap.from_list('teal',['#f3f5fa','#c6e4e5','#73bec3','#208897','#00546e'])
    for ax,d in zip(axs,dslist):
        sub=[r for r in events if r['event_type']=='official' and r['dataset']==d and r['method'] in main]
        ids=sorted(set(r['event_id'] for r in sub),key=lambda k:int(k) if d=='swat' else k)
        assert len(ids)==(50 if d=='hai' else 36)
        arr=np.empty((6,len(ids)))
        for i,m in enumerate(main):
            for j,key in enumerate(ids):
                a=needed(sub,method=m,event_id=key)
                arr[i,j]=float(a['coverage'])
                rr.append({k:a[k] for k in ['dataset','seed','method','event_id','n','alarms','hit','coverage','pre_rate','cross_boundary']})
                if a['hit']=='True':ax.scatter(j,i,color='#151e2a',s=8,linewidth=.38,edgecolor='white')
        pic=ax.imshow(arr,vmin=0,vmax=1,aspect='auto',cmap=cmap,interpolation='nearest')
        ax.set_yticks(range(6),main);ax.set_xticks(range(len(ids)),ids,rotation=90 if d=='hai' else 0,fontsize=8)
        ax.set_xticks(np.arange(.5,len(ids)),minor=True);ax.set_yticks(np.arange(.5,6),minor=True)
        ax.grid(which='minor',color='white',linewidth=.7)
        ax.tick_params(axis='both',which='both',length=0)
        ax.set_title(dslabel[d]+'    ·    '+str(len(ids))+' 件攻击，按原编号排列',loc='left',pad=12,fontsize=11.7)
        for sp in ax.spines.values():sp.set_visible(False)
    bar=f.colorbar(pic,cax=f.add_axes([.30,.065,.45,.016]),orientation='horizontal')
    bar.ax.xaxis.set_major_formatter(PercentFormatter(1))
    f.text(.275,.07,'覆盖率',ha='right',va='center')
    tab(figdir/'events_plot.csv',rr);export(f,'02_event_coverage')
def resource():
    e=rows(tb/'efficiency.csv');m=rows(tb/'main.csv')
    f,axs=plt.subplots(2,3,figsize=(13.8,7.45))
    heading(f,'同机单端点开销与检测表现','种子 1   /   CPU 单线程，batch = 1，5 轮各 1,000 点。均为完整排序版，AP 用共同测试端点，报警阈值另由正常 B 的 q99 确定。')
    f.subplots_adjust(left=.105,right=.958,top=.77,bottom=.095,hspace=.47,wspace=.32)
    data=[];titles=['推理文件  ·  KiB（对数）','平均时延  ·  ms（对数）','平均精确率  ·  AP']
    for i,d in enumerate(dslist):
        rr=[]
        for k in main:
            cost=needed(e,dataset=d,method=k,device='cpu');metric=needed(m,dataset=d,method=k)
            vals=(int(cost['inference_bytes'])/1024,float(cost['mean_ms']),float(metric['AP']))
            rr.append(vals);data.append(dict(dataset=d,seed=1,method=k,device='cpu',KiB=vals[0],ms=vals[1],AP=vals[2]))
        for j,ax in enumerate(axs[i]):
            col=np.array(rr)[:,j]
            if j<2:
                ax.set_xscale('log')
                lo=col.min()/1.5;hi=col.max()*((col.max()/lo)**.44)
            else:lo,hi=0,1
            ax.set_xlim(lo,hi);ax.set_ylim(5.6,-.6)
            for t,(v,k) in enumerate(zip(col,main)):
                ax.plot([lo,v],[t,t],color=palette[k],lw=3,solid_capstyle='round')
                ax.scatter([v],[t],color=palette[k],s=44,zorder=3)
                ax.annotate(format(v,',.1f' if j==0 else '.3f'),(v,t),xytext=(8,0),textcoords='offset points',va='center',fontsize=9.5)
            ax.set_yticks(range(6),main if j==0 else ['']*6);ax.tick_params(axis='y',length=0)
            ax.set_title((dslabel[d]+'    ' if j==0 else '')+titles[j],loc='left',fontsize=11.3,pad=11)
            ax.grid(axis='x',color='#e4ebf0',lw=.65);ax.set_axisbelow(True)
    tab(figdir/'resource_plot.csv',data);export(f,'03_efficiency')
if __name__=='__main__':execute({'pr':pr,'events':eventsplot,'resource':resource}[sys.argv[1]])
