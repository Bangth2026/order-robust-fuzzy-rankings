"""E6: planted scale. Truth = product under a hidden order-preserving scale. Are certified answers always right? Does ScaleFit recover the ranking from pairwise answers with error rate eps?"""
import json,sys,numpy as np
from fkg import *
from fit import *
rng=np.random.default_rng(2); out=[]
for n in('onet20k','ppi5k','junyi'):
    x=load(n)
    if n=='ppi5k': x=pd.concat([x,x.rename(columns=dict(h='t',t='h'))]).groupby(['h','r','t'],as_index=False).w.max()
    G=FKG(x); keys=list(G.out); As=[]
    while len(As)<60:
        i=rng.integers(len(x)); h,r,t=x.h.values[i],x.r.values[i],x.t.values[i]
        rs=[r2 for r2 in x.r.unique() if (t,r2) in G.out]
        if not rs: continue
        A=answers(G,[(h,[r,rng.choice(rs)])])
        if 20<=len(A)<=600: As.append(A)
    k=knots(x.w.values,12); Blv=basis(G.lv,k); d0=np.maximum(np.diff(np.log(np.maximum(k,1e-3))),1e-6)
    for rep in range(10):
        u=scales(G.K,G.u0,None,rep+1,np.random.default_rng(100+rep))[-1]
        V=[];off=[0];pi=[];pj=[];sp=[];tot=0;bad=0;cn=0;o=0;pr=[]
        for q,A in enumerate(As):
            ts,v,of=pack(A); c=cost(u,v,of); nom=cost(G.u0,v,of); rows=np.argsort(nom)[:10]
            if rep<3:
                ts,_,_,S,m,_,_=cert_query(G,A,10,None,scales(G.K,G.u0,None,40,rng),rows); cert=(m!=1).sum(1)<10
                true=(c[None]<c[rows][:,None]-1e-12).sum(1)<10; cn+=cert.sum();bad+=(cert&~true).sum()
            V.append(v);off+=list(of[1:]+off[-1]); i=rng.integers(0,len(ts),60)+o;j=rng.integers(0,len(ts),60)+o; cc=np.concatenate([np.zeros(o),c]); m=np.abs(cc[i]-cc[j])>1e-12; i,j=i[m],j[m]; s=cc[i]<cc[j]
            pr.append((np.where(s,i,j),np.where(s,j,i))); o+=len(ts)
        V=np.vstack(V);off=np.array(off);F=Blv[V].sum(1); tr=np.concatenate([np.stack(p,1) for p in pr[:30]]);te=np.concatenate([np.stack(p,1) for p in pr[30:]])
        for eps in(0,.2):
            for m in(50,200,1000):
                z=tr[rng.choice(len(tr),min(m,len(tr)),False)]; fl=rng.random(len(z))<eps; p=np.where(fl,z[:,1],z[:,0]);q=np.where(fl,z[:,0],z[:,1])
                d=scalefit(F,off,p,q,d0,1e-4,it=5); c=cost_arg(F,off,d)[0]; c0=cost(G.u0,V,off); acc=lambda c:float(((c[te[:,0]]<c[te[:,1]]-1e-12)+.5*(abs(c[te[:,0]]-c[te[:,1]])<=1e-12)).mean())
                out.append(dict(ds=n,rep=rep,eps=eps,m=m,fit=acc(c),nominal=acc(c0),godel=acc(-np.maximum.reduceat(V.min(1),off[:-1]).astype(float)),certified=int(cn),wrong=int(bad)))
json.dump(out,open('../results/e6.json','w')); d=pd.DataFrame(out); print(d.groupby(['ds','eps','m'])[['nominal','godel','fit']].mean().round(3)); print(d[d.rep<3].groupby('ds')[['certified','wrong']].max())
