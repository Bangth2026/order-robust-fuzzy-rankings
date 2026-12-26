"""Figures of ScaleAsk (fig3) and ScaleFit (fig4), no longer part of the paper."""
import json,glob,numpy as np,pandas as pd,matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'axes.spines.top':False,'axes.spines.right':False,'savefig.dpi':220})
C=['#2a5caa','#c8553d','#3a8f6b','#8a5fb0','#b08a2e']; R='../results/'
NM=dict(nl27k='NL27k',cn15k='CN15k',junyi='Junyi',onet20k='O*NET20K',ppi5k='PPI5k')
# Fig 3: settling a query
r=[]
for f in glob.glob(R+'e18_*.json'): r+=json.load(open(f))
q=pd.DataFrame([dict(ds=x['ds'],eps=x['eps'],s=x['s'],B=b,c=c) for x in r for b,c,*_ in x['o']]); q=q[q.eps==0]; B=[0,2,5,10,20]
fig,ax=plt.subplots(1,4,figsize=(7.4,2.6),sharey=True)
for a,d in zip(ax,('cn15k','junyi','onet20k','ppi5k')):
    for s_,l,c,ls in(('lookahead','one-step lookahead',C[3],'-'),('committee','ScaleAsk',C[0],'-'),('open','random open pair',C[2],'--'),('margin','smallest margin',C[4],'-.'),('regret','largest regret','#777777',(0,(1,1))),('random','random answers',C[1],':')):
        a.plot(range(5),q[(q.ds==d)&(q.s==s_)].groupby('B').c.mean()[B],ls=ls,color=c,marker='o',ms=3,label=l)
    a.set_title(NM[d],fontsize=9);a.set_xticks(range(5));a.set_xticklabels(B,fontsize=7.5);a.set_xlabel('path comparisons',fontsize=8);a.set_ylim(3,10.2)
ax[0].set_ylabel('certified answers in top 10'); h,l=ax[0].get_legend_handles_labels(); fig.legend(h,l,ncol=6,loc='lower center',frameon=False,fontsize=6.8); fig.tight_layout(rect=(0,.08,1,1)); fig.savefig('fig3.png');plt.close()
# Fig 4: word-disjoint correlations
S=['MEN','WS353','MTurk771','SimLex','SimVerb','HyperLex','RW']; fig,ax=plt.subplots(1,2,figsize=(7.4,3.0),sharey=True); y=np.arange(7)
for a,v,t in zip(ax,('full','nowordnet_nodirect'),('(a) All sources, word-disjoint folds','(b) No WordNet, no direct link')):
    e=[json.load(open(R+f'e19_{v}_{s}_0.001.json')) for s in S]; fx=[k for k in e[0] if '/' in k]
    for i in y:
        w=[e[i][k] for k in fx]; a.plot([i-.25]*2,[min(w),max(w)],color='#999',lw=5,solid_capstyle='butt',label='16 fixed scorings' if i==0 else None)
    g=lambda k:[z[k] for z in e]
    a.plot(y-.08,g('one_shape_const'),'s',ms=4.5,color=C[4],label='one learned scale'); a.plot(y+.08,g('rel_const_oneshape'),'o',ms=5,color=C[0],label='one scale, weight per relation'); a.plot(y+.22,g('gbdt_mono'),'^',ms=4.5,color=C[2],label='monotone trees'); a.plot(y+.36,g('numberbatch'),'x',ms=5,color=C[1],label='Numberbatch vectors')
    a.set_xticks(y);a.set_xticklabels(S,rotation=35,ha='right',fontsize=7.5);a.set_title(t,loc='left',fontsize=9)
ax[0].set_ylabel('Spearman correlation\nwith human ratings');ax[0].set_ylim(0,.95); h,l=ax[0].get_legend_handles_labels(); fig.legend(h,l,ncol=5,loc='lower center',frameon=False,fontsize=6.8,columnspacing=1,handletextpad=.3); fig.tight_layout(rect=(0,.07,1,1)); fig.savefig('fig4.png')
