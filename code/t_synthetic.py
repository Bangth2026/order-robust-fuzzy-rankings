"""How often mixtures matter in random data. Answers with n proofs of m links on one scale, degrees uniform on L levels below 1 and 1.
Pairs (a,b): b is one random proof, or n proofs. Counts pairs with a at least as good under every scale, and those that need a mixture."""
import sys,json,numpy as np,time
from scipy.optimize import linprog
from fkg import scales
m,n,nb_,L=map(int,sys.argv[1:5]); N=int(sys.argv[5]); rng=np.random.default_rng(m*1000+n)
def holds(PA,Q):
    D=np.array([[(P<=t).sum()-(Q<=t).sum() for t in range(L)] for P in PA]).T
    r=linprog(np.append(np.zeros(len(PA)),1),A_ub=np.hstack([D,-np.ones((L,1))]),b_ub=np.zeros(L),A_eq=[[1]*len(PA)+[0]],b_eq=[1],bounds=[(0,None)]*len(PA)+[(None,None)],method='highs'); return r.fun<=1e-9
U=scales(L+1,None,None,400,rng); dom=mix=0; t=time.time()
for i in range(N):
    A=np.sort(rng.integers(0,L+1,(n,m)),1); B=np.sort(rng.integers(0,L+1,(nb_,m)),1)
    un=[q for q in B if not (A>=q).all(1).any()]
    if not un: dom+=1; continue
    ca=U[:,A].sum(2).min(1); cb=U[:,B].sum(2).min(1)
    if (ca>cb+1e-9).any(): continue
    mix+=all(holds(A,q) for q in un)
print(json.dumps(dict(m=m,n=n,nb=nb_,L=L,N=N,dom=dom,mix=mix,s=round(time.time()-t,1))),flush=True)
