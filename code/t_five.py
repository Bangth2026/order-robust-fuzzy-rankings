import itertools,numpy as np,time
from scipy.optimize import linprog
m=5; PR=[p for p in itertools.combinations_with_replacement(range(m),m)]; P=np.array(PR); cnt=np.array([[(p<=t).sum() for t in range(m-1)] for p in P]); q=np.arange(1,m)
und=np.array([i for i in range(len(P)) if not (cnt[i]<=q).all()]); V=cnt[und]-q; n=len(V); le=(V[:,None]<=V[None]).all(2); comp=le|le.T; t=time.time()
def feas(F): return linprog(np.zeros(len(F)),A_ub=V[list(F)].T.astype(float),b_ub=np.zeros(m-1),A_eq=np.ones((1,len(F))),b_eq=[1],method='highs').status==0
level=[(i,) for i in range(n)]; found=[];fs=set()
for size in range(2,6):
    keep=[];c=0
    for F in level:
        ok=~comp[list(F)].any(0); ok[:F[-1]+1]=False
        for j in np.flatnonzero(ok):
            G=F+(int(j),)
            if size>2 and any(frozenset(G[:i]+G[i+1:]) in fs for i in range(size)) : continue
            A=V[list(G)]; c+=1
            if not ((A.max(0)<=0)|(A.min(0)<0)|((A.min(0)<=0)&(A.max(0)<=0))).all():
                keep.append(G); continue
            if feas(G): found.append(G);fs.add(frozenset(G))
            else: keep.append(G)
    # sets containing a found pair etc. drop
    level=[G for G in keep if not any(frozenset(s) in fs for r in range(2,size) for s in itertools.combinations(G,r))]
    print(size,c,len(found),len(level),round(time.time()-t),flush=True)
mini=[f for f in found if not any(set(d)!=set(f) and all(any(le[p,r] for p in f) for r in d) for d in fs)]
print('minimal',len(mini))
for f in mini: print('  ',tuple((PR[und[i]],) for i in f))
