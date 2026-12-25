"""Theorem 5 with separate scales. For a pattern (m_1,...,m_R): enumerate the minimal mixture families that are not dominance, then search
for a t-norm on a chain of n elements that ranks Q strictly above every proof of a family. usage: t_patterns.py 3,2 11 [seconds] [indices of families]"""
import itertools,sys,time,numpy as np
from scipy.optimize import linprog
from t_chain_sat import Chain
M=[int(z) for z in sys.argv[1].split(',')]; ns=[int(z) for z in sys.argv[2].split(',')]; lim=float(sys.argv[3]) if len(sys.argv)>3 else 100; only=[int(z) for z in sys.argv[4].split(',')] if len(sys.argv)>4 else None
PR=list(itertools.product(*[list(itertools.combinations_with_replacement(range(m),m)) for m in M]))
cnt=np.array([[sum(x<=t for x in p[r]) for r,m in enumerate(M) for t in range(m-1)] for p in PR]); q=np.array([t+1 for m in M for t in range(m-1)])
und=[i for i in range(len(PR)) if not (cnt[i]<=q).all()]; D=(cnt[:,None]<=cnt[None]).all(2)
found=[]; t0=time.time()
for size in range(2,len(q)+2):
    for c in itertools.combinations(und,size):
        if any(D[a,b] for a in c for b in c if a!=b): continue
        if any(f<=set(c) for f in found): continue
        A=cnt[list(c)].T
        if (A.min(1)>q).any(): continue
        if linprog(np.zeros(size),A_ub=A,b_ub=q,A_eq=np.ones((1,size)),b_eq=[1],method='highs').status==0: found.append(set(c))
    print('size',size,len(found),round(time.time()-t0),flush=True)
mini=[f for f in found if not any(d!=f and all(any(D[p,r] for p in f) for r in d) for d in found)]
# drop isomorphic copies (relations with equal m)
seen=set();F=[]
for f in mini:
    P=[PR[i] for i in f]; ks=min(tuple(sorted(tuple(p[s] for s in perm) for p in P)) for perm in itertools.permutations(range(len(M))) if [M[s] for s in perm]==M)
    if ks not in seen: seen.add(ks);F.append(ks)
print(M,'minimal',len(mini),'up to symmetry',len(F),flush=True)
for f in F: print(' ',f)
off=np.cumsum([0]+M); fl=lambda p:[off[r]+x for r in range(len(M)) for x in p[r]]; Q=fl(tuple(tuple(range(m)) for m in M))
def test(C,f):
    act=C.new(); lv=[C.num() for _ in range(off[-1])]
    for r,m in enumerate(M):
        for i in range(off[r],off[r]+m-1):
            for k in range(1,C.n): C.s.add_clause([-act,-lv[i][k],lv[i+1][k]])
    memo={}
    def val(P):
        P=tuple(sorted(P))
        if P in memo: return memo[P]
        w=lv[P[0]] if len(P)==1 else C.prod(val(P[:-1]),lv[P[-1]],act); memo[P]=w; return w
    a=val(Q)
    for p in f:
        b=val(fl(p)); z=[C.new() for _ in range(1,C.n)]; C.s.add_clause([-act]+z)
        for k in range(1,C.n): C.s.add_clause([-act,-z[k-1],a[k]]); C.s.add_clause([-act,-z[k-1],-b[k]])
    r=C.s.solve(assumptions=[act]); out=None
    if r:
        m=set(l for l in C.s.get_model() if l>0); g=lambda v:max([k for k in range(1,C.n) if v[k] in m],default=0)
        out=([g(v) for v in lv],g(a),[[max([k for k in range(1,min(x,y)+1) if C.g(x,y,k) in m],default=0) for y in range(C.n)] for x in range(C.n)])
    C.s.add_clause([-act]); return out
for n in ns:
    C=Chain(n)
    for i,f in enumerate(F):
        if only and i not in only: continue
        t=time.time(); r=test(C,f); print(n,i,'FOUND' if r else 'none',round(time.time()-t,1),flush=True)
        if r:
            print(f,'levels',r[0],'Q',r[1]); [print(*z) for z in r[2]]; sys.exit()
        if time.time()-t0>lim: print('time');sys.exit()
