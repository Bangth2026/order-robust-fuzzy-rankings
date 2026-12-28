import json,glob,numpy as np,pandas as pd,matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt, matplotlib.ticker
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'axes.spines.top':False,'axes.spines.right':False,'savefig.dpi':600,'pdf.fonttype':42})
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
a.set_xlabel('exponent p of the Aczél–Alsina t-norm'); a.set_ylabel('relative cost gap'); a.set_title('(b) The winner depends on the t-norm',loc='left',fontsize=9)
print('flip p',p[np.argmax(np.sign(d)!=np.sign(d[0]))], d[0],d[-1]); fig.tight_layout();[fig.savefig('Figure_1.'+s) for s in('pdf','png')];plt.close()
# Fig 2
e=pd.concat([pd.read_json(f,lines=True) for f in glob.glob(R+'e1c_*.jsonl')]); rh=['1.1','1.25','1.5','2','4','None']; NM=dict(nl27k='NL27k',cn15k='CN15k',junyi='Junyi',onet20k='O*NET20K',ppi5k='PPI5k')
fig,ax=plt.subplots(2,2,figsize=(7.2,6.0),sharey=True); ax=ax.ravel(); MK=['o','s','^','D','v']; LS=['-','--','-.',':',(0,(5,1,1,1,1,1))]
for a,t in zip(ax,('2p','3p','2i','pi')):
    for i,d in enumerate(NM):
        x=e[(e.ds==d)&(e.tp==t)]
        if len(x)<5: continue
        a.plot(range(6),[x['cert_'+r].mean() for r in rh],color=C[i],marker=MK[i],ls=LS[i],ms=5,lw=1.5,label=NM[d]); a.plot([6.3],[x.cvx.mean()],color=C[i],marker=MK[i],ms=6.5,mfc='white',ls='none')
    a.axvline(5.65,color='#bbb',lw=.7); a.set_title(t,fontsize=11); a.set_xticks(list(range(6))+[6.3]); a.set_xticklabels(rh[:-1]+['order\nonly','cvx'],fontsize=9.5); a.tick_params(axis='y',labelsize=9.5); a.set_xlabel('distortion ρ',fontsize=10); a.set_ylim(0,1.03); a.set_xlim(-.3,6.8)
for a in(ax[0],ax[2]): a.set_ylabel('share certified',fontsize=10)
h,l=ax[0].get_legend_handles_labels(); fig.legend(h,l,ncol=5,loc='lower center',frameon=False,fontsize=10,handlelength=3); fig.tight_layout(rect=(0,.045,1,1)); [fig.savefig('Figure_2.'+s) for s in('pdf','png')];plt.close()
# Fig 3: certified share for convex generators against the median degree of the listed answers, along the logistic maps of e42.py sweep
sw=pd.concat([pd.read_json(f,lines=True) for f in sorted(glob.glob(R+'e42_sweep_*.jsonl'))]); sw=sw[sw.a.notna()].copy(); sw['cv']=sw.cvx_cert.map(np.mean); g=sw.groupby(['tp','model','ds','tau','delta']).agg(cv=('cv','mean'),med=('score','median')).reset_index()
fig,ax=plt.subplots(1,2,figsize=(7.2,3.3),sharey=True); LAB={('complex','fb15k237'):'ComplEx, FB15k-237',('complex','codexm'):'ComplEx, CoDEx-M',('transe','fb15k237'):'TransE, FB15k-237',('transe','codexm'):'TransE, CoDEx-M'}
for a,t in zip(ax,('2i','2p')):
    for i,(k,l) in enumerate(LAB.items()):
        x=g[(g.tp==t)&(g.model==k[0])&(g.ds==k[1])]; y=x[x.tau==1].sort_values('delta'); z=x[x.tau!=1]
        a.plot(y.med,y.cv,color=C[i],marker=MK[i],ls=LS[i],ms=5,lw=1.5,label=l); a.plot(z.med,z.cv,color=C[i],marker=MK[i],ms=6,mfc='white',ls='none')
    a.set_xscale('logit'); a.xaxis.set_minor_locator(matplotlib.ticker.NullLocator()); T=[1e-4,.01,.5,.99,.9999] if g.med.min()<3e-3 else [.01,.1,.5,.9,.99,.999]; a.set_xticks(T); a.set_xticklabels([f'{v:g}' for v in T]); a.set_title(t,fontsize=11); a.set_xlabel('median degree of the listed answers',fontsize=10); a.set_ylim(0,1.03)
ax[0].set_ylabel('share certified, convex generators',fontsize=9.5); h,l=ax[0].get_legend_handles_labels(); fig.legend(h,l,ncol=4,loc='lower center',frameon=False,fontsize=8.5,handlelength=3); fig.tight_layout(rect=(0,.07,1,1)); [fig.savefig('Figure_3.'+s) for s in('pdf','png')];plt.close()
