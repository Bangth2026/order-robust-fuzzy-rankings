import json,glob,numpy as np,pandas as pd,matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'axes.spines.top':False,'axes.spines.right':False,'savefig.dpi':220})
C=['#2a5caa','#c8553d','#3a8f6b','#8a5fb0','#b08a2e']; R='../results/'
# Fig 1: worked example
fig,ax=plt.subplots(1,2,figsize=(7.2,2.9),gridspec_kw=dict(width_ratios=[1.15,1]))
a=ax[0];a.axis('off');a.set_xlim(0,10);a.set_ylim(0,6)
def bx(x,y,t,c='#eef2f8'): a.text(x,y,t,ha='center',va='center',fontsize=7.5,bbox=dict(boxstyle='round,pad=.35',fc=c,ec='#667'))
bx(1.1,3,'adding\nfractions'); bx(8.4,4.9,'writing\nfractions','#dfe9f7'); bx(8.6,1.1,'mixed\nnumbers','#f7e4df')
for y,l,c in((4.9,('.519','.778'),C[0]),(1.1,('.556','.707'),C[1])):
    a.plot([4.9],[y],'o',color='#667',ms=5); a.annotate('',(4.75,y-.1*np.sign(y-3)),(2.2,3+.65*np.sign(y-3)),arrowprops=dict(arrowstyle='->',color=c)); a.annotate('',(7.05,y),(5.1,y),arrowprops=dict(arrowstyle='->',color=c))
    a.text(2.9,(y+3)/2+.75*np.sign(y-3),l[0],color=c,ha='center');a.text(6,y+.3,l[1],color=c,ha='center')
a.text(6.2,3.0,'product: .404 > .393\nminimum: .519 < .556',ha='center',va='center',fontsize=8.5); a.set_title('(a) One query, two answers',loc='left',fontsize=9)
a=ax[1]; p=np.linspace(.3,5,200); u=lambda x:(-np.log(x))**p; d=(u(.556)+u(.707))-(u(.519)+u(.778)); a.axhline(0,color='#999',lw=.8); d=d/(u(.519)+u(.778)); a.plot(p,d,color='k')
a.fill_between(p,0,d,where=d>0,color=C[0],alpha=.3);a.fill_between(p,0,d,where=d<0,color=C[1],alpha=.3); a.axvline(1,color='#999',ls=':'); a.text(1.05,min(d)*.6,'product',fontsize=8)
a.set_xlabel('exponent p of the scale φ(x) = exp(−(−ln x)$^p$)'); a.set_ylabel('relative cost gap'); a.set_title('(b) The winner depends on the scale',loc='left',fontsize=9)
print('flip p',p[np.argmax(np.sign(d)!=np.sign(d[0]))], d[0],d[-1]); fig.tight_layout();fig.savefig('fig1.png');plt.close()
# Fig 2
e=pd.concat([pd.read_json(f,lines=True) for f in glob.glob(R+'e1c_*.jsonl')]); rh=['1.1','1.25','1.5','2','4','None']; NM=dict(nl27k='NL27k',cn15k='CN15k',junyi='Junyi',onet20k='O*NET20K',ppi5k='PPI5k')
fig,ax=plt.subplots(1,4,figsize=(7.4,2.8),sharey=True); MK=['o','s','^','D','v']; LS=['-','--','-.',':',(0,(5,1,1,1,1,1))]
for a,t in zip(ax,('2p','3p','2i','pi')):
    for i,d in enumerate(NM):
        x=e[(e.ds==d)&(e.tp==t)]
        if len(x)<5: continue
        a.plot(range(6),[x['cert_'+r].mean() for r in rh],color=C[i],marker=MK[i],ls=LS[i],ms=3.5,lw=1.2,label=NM[d]); a.plot([6.3],[x.cvx.mean()],color=C[i],marker=MK[i],ms=5,mfc='white',ls='none')
    a.axvline(5.65,color='#bbb',lw=.7); a.set_title(t,fontsize=9); a.set_xticks(list(range(6))+[6.3]); a.set_xticklabels(rh[:-1]+['order\nonly','cvx'],fontsize=6.5); a.set_xlabel('distortion ρ',fontsize=8); a.set_ylim(0,1.02); a.set_xlim(-.3,6.8)
ax[0].set_ylabel('share of top-10 answers certified'); h,l=ax[0].get_legend_handles_labels(); fig.legend(h,l,ncol=5,loc='lower center',frameon=False,fontsize=8,handlelength=3); fig.tight_layout(rect=(0,.08,1,1)); fig.savefig('fig2.png');plt.close()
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
