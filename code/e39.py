"""E39 (Section 7). Short lists on the Junyi graph: how often do the certificate and the score margin point at different answers?
All queries of the graph are taken, not a sample: every exercise from which a chain of two (three) links leads to more than k answers.
A query is mixed if some of its first k answers are certified and some are not. In a mixed query the two rules disagree if an answer without a certificate has a
larger score margin over rank k+1 than a certified one, so that no threshold on the margin gives the labels. The disagreement matters in ordinary use if such an
answer leaves the first k for more than one in twenty of the 300 drawn t-norms of e29.py.
usage: e39.py     writes ../results/e39_junyi.json"""
import json; from sampler import *; from e38 import lgen,EXPO,FAM
x,G=graph('junyi'); R=[]; c_=-np.log(np.clip(G.lv,1e-9,1)); US=[np.exp(np.minimum(p*np.array([lgen(c,int(f)) for c in c_]),700)) for f,p in zip(FAM,EXPO)]
for m in(2,3):
    for h in sorted({h for h,_ in G.out}):
        A=answers(G,[(h,[0]*m)])
        for k in(3,5,10):
            if len(A)<=k: continue
            ts,V,off=pack(A); c0=cost(G.u0,V,off); rows=np.flatnonzero((c0[None]<c0[:,None]-1e-9).sum(1)<k)
            cert=(cert_query(G,A,k,None,G.u0[None],rows)[4]!=1).sum(1)<k; mg=np.sort(c0)[k]-c0[rows]; dis=leave=False; mixed=bool(cert.any() and not cert.all())
            if mixed:
                w=~cert&(mg>mg[cert].min()+1e-9); dis=bool(w.any()); a=np.zeros(len(rows))
                for u,f in zip(US,FAM): c=cost(u,V,off); c=np.minimum(c,1) if f==2 else c; a+=(c[None]<c[rows][:,None]-1e-12*np.abs(c[rows][:,None])).sum(1)<k
                assert (a[cert]==300).all(); leave=bool((w&(a<285)).any())
            R.append(dict(m=m,k=k,answers=len(A),top=len(rows),cert=int(cert.sum()),mixed=mixed,disagree=dis,leave=leave))
d=pd.DataFrame(R); json.dump(R,open('../results/e39_junyi.json','w')); d['none']=d.cert==0; d['all_']=d.cert==d.top
print(d.groupby(['m','k']).agg(queries=('top','size'),mixed=('mixed','sum'),none=('none','sum'),all_=('all_','sum'),disagree=('disagree','sum'),leave=('leave','sum')))
