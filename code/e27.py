"""An example from the Junyi graph where a mixture of two proofs, but no single proof, certifies a comparison (four links on one scale)."""
from fkg import *
x=load('junyi'); y=pd.concat([pd.read_csv(D+'jy/relationship_annotation_%s.csv'%s) for s in('training','testing')]); nm=sorted(set(y.Exercise_A)|set(y.Exercise_B)); G=FKG(x)
rng=np.random.default_rng(3); U=scales(G.K,None,None,300,rng); found=[]
for (h,r) in G.out:
    A=answers(G,[(h,[0]*4)])
    if not 20<=len(A)<=400: continue
    ts,V,off=pack(A); S=np.array([cost(u,V,off) for u in U]); top=np.flatnonzero((S.shape[1]>0)&((cost(G.u0,V,off)[None]<cost(G.u0,V,off)[:,None]-1e-9).sum(1)<10))
    for a in top:
        for b in range(len(ts)):
            if a==b or (S[:,a]>S[:,b]+1e-9).any(): continue
            PA=V[off[a]:off[a+1]]; un=[q for q in V[off[b]:off[b+1]] if not (PA>=q).all(1).any()]
            if un and all(lp(PA,q)<=1e-9 for q in un): found.append((h,ts[a],ts[b],[np.round(G.lv[p]*9,2).tolist() for p in PA],[np.round(G.lv[q]*9,2).tolist() for q in un]))
print(len(found))
for f in sorted(found,key=lambda f:len(f[3])*len(f[4]))[:4]: print(nm[f[0]],'|',nm[f[1]],'|',nm[f[2]],f[3],f[4])
