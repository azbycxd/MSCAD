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
    heading(f,'共同评价端点的精确率与召回率','种子 1   /   括号内为 AP，阶梯保留并列分数的跳跃。圆点为正常 B 共同端点 q99 运行点。')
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
            ax.step(rr[ix],pp[ix],where="post",label=f"{name} ({float(m['AP']):.3f})",color=palette[name],lw=1.95 if name=='STAGE' else 1.2)
            ax.scatter(float(m['recall']),float(m['precision']),s=36,c=palette[name],edgecolors='white',lw=.8,zorder=10)
            view.extend(dict(dataset=d,method=name,seed=1,sequence=int(i),precision=pp[i],recall=rr[i]) for i in ix)
        ax.set(xlim=(-.01,1.01),ylim=(-.012,1.015),xlabel='召回率',ylabel='精确率')
        ax.grid(color='#e2e9ef',lw=.6);ax.set_axisbelow(True)
        ax.legend(loc='upper center',bbox_to_anchor=(.5,-.154),frameon=False,ncol=3,fontsize=8.9,columnspacing=1.12,handlelength=1.6)
    with np.load(figdir/'pr_raw.npz',allow_pickle=False) as raw:
        for k,v in full.items():assert np.array_equal(raw[k],v)
    export(f,'01_precision_recall_steps')
if __name__=='__main__':execute(pr)
