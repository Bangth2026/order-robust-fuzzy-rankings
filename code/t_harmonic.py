# check the harmonic criterion by random search + tight family via LP
import numpy as np, itertools
from fractions import Fraction as F
from scipy.optimize import linprog
def cert(PA,Q,L):  # PA list of proofs; proof = list over relations of sorted level tuples; levels 0..L-1, L-1 = top (cost 0 in rel. scale)
    R=len(Q); K=R*(L-1)
    def cnt(P): return np.concatenate([[sum(x<=t for x in P[r]) for t in range(L-1)] for r in range(R)]).astype(float)
    A=np.array([cnt(Q)-cnt(P) for P in PA]); # max z: z<= d.(NP-NQ)
    M=np.hstack([A,np.ones((len(A),1))]); r=linprog(np.append(np.zeros(K),-1.),A_ub=M,b_ub=np.zeros(len(A)),A_eq=np.append(np.ones(K),0.)[None],b_eq=[1.],bounds=[(0,None)]*K+[(None,None)],method='highs'); return -r.fun<=1e-9
dom=lambda P,Q:all(all(p>=q for p,q in zip(a,b)) for a,b in zip(P,Q))
def tight(ms):
    R=len(ms); L=max(ms)+1; Q=[tuple(list(range(m-1))+[L-1]) for m in ms]; PA=[]
    for r,m in enumerate(ms):
        for i in range(2,m+1):
            P=[tuple([L-1]*k) for k in ms]; P[r]=tuple([i-2]*i+[L-1]*(m-i)); PA.append(P)
    if not PA: return None,None
    return cert(PA,Q,L),any(dom(P,Q) for P in PA)
H=lambda m:sum(F(1,i) for i in range(1,m+1))
for ms in [(2,),(3,),(4,),(5,),(1,1),(2,1),(3,1),(2,2),(3,2),(2,1,1),(2,2,1),(3,1,1)]:
    print(ms,'sum',float(sum(H(m)-1 for m in ms)),'tight family (certified, dominated):',tight(ms))
rng=np.random.default_rng(0); bad={}
for ms in [(2,),(3,),(1,1),(2,1),(3,1),(2,1,1),(4,),(2,2)]:
    mix=0;n=0
    for _ in range(2500):
        L=6; rp=lambda:[tuple(sorted(rng.integers(0,L,m))) for m in ms]; Q=rp(); PA=[P for P in (rp() for _ in range(6)) if not dom(P,Q)]
        if not PA: continue
        n+=1; mix+=cert(PA,Q,L)
    print(ms,n,'certified without dominance:',mix)
