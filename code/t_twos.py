import itertools,numpy as np,time,sys
from scipy.optimize import linprog
k=4; V=np.array([v for v in itertools.product((-1,0,1),repeat=k) if 1 in v],np.int8); n=len(V); t=time.time()
idx={tuple(v):i for i,v in enumerate(V)}; perms=list(itertools.permutations(range(k))); PT=np.array([[idx[tuple(V[i][list(p)])] for i in range(n)] for p in perms])
le=(V[:,None]<=V[None]).all(2); comp=(le|le.T)
def feas(F):
    A=V[list(F)].T.astype(float); r=linprog(np.zeros(len(F)),A_ub=A,b_ub=np.zeros(k),A_eq=np.ones((1,len(F))),b_eq=[1],method='highs'); return r.status==0
found=[];fs=set()
# grow antichains, canonical by perms
level=[(i,) for i in range(n)]
def canon(F): return min(tuple(sorted(PT[p][list(F)])) for p in range(len(perms)))
level=sorted({canon(F) for F in level})
for size in range(2,k+2):
    new=set()
    for F in level:
        for j in range(n):
            if j in F or comp[list(F),j].any(): continue
            new.add(canon(F+(j,)))
    keep=[];g=0
    for F in new:
        A=V[list(F)]
        if any(frozenset(s) in fs for r in range(2,size) for s in itertools.combinations(F,r)): continue
        ok=((A.max(0)<=0)|(A.min(0)<0)).all()
        if ok and feas(F):
            for p in PT: fs.add(frozenset(p[list(F)].tolist()))
            found.append(F); continue
        keep.append(F)
    level=keep; print(size,len(new),len(found),round(time.time()-t),flush=True)
allf=list(fs)
def weaker(d,f): return d!=f and all(any(le[p,r] for p in f) for r in d)
mini=[f for f in found if not any(weaker(d,frozenset(f)) for d in allf)]
print('minimal',len(mini))
for f in mini: print('  ',tuple(tuple(tuple({1:(0,0),0:(0,1),-1:(1,1)}[int(x)]) for x in V[i]) for i in f))
