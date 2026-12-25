import itertools,sys,time,numpy as np
from pysat.solvers import Cadical153
class Chain:
    def __init__(s,n):
        s.n=n;s.c=0;s.s=Cadical153();N=lambda:s.new()
        s.T={(x,y,k):N() for x in range(n) for y in range(x,n) for k in range(1,n)};g=s.g;S=s.s
        for x in range(n):
            for y in range(x,n):
                for k in range(1,n):
                    if k>1:S.add_clause([-g(x,y,k),g(x,y,k-1)])
                    if k>x:S.add_clause([-g(x,y,k)])
                    if y==n-1:S.add_clause([g(x,y,k)] if k<=x else [-g(x,y,k)])
                    if x+1<=y:S.add_clause([-g(x,y,k),g(x+1,y,k)])
                    if y+1<n:S.add_clause([-g(x,y,k),g(x,y+1,k)])
        R=range(1,n-1)
        for x in R:
            for y in R:
                for z in R:
                    if x>z:continue
                    for p,q,r in((x,y,z),(z,y,x)):
                        for a in range(1,min(p,q)+1):
                            for b in range(0,min(q,r)+1):
                                for k in range(1,min(a,r)+1):
                                    cl=[-g(p,q,a),-g(a,r,k),g(q,r,b+1)]
                                    if b>0 and k<=min(p,b):cl.append(g(p,b,k))
                                    S.add_clause(cl)
    def new(s): s.c+=1;return s.c
    def g(s,x,y,k): return s.T[(min(x,y),max(x,y),k)]
    def num(s):
        v=[None]+[s.new() for _ in range(1,s.n)]
        for k in range(2,s.n):s.s.add_clause([-v[k],v[k-1]])
        return v
    def prod(s,u,v,act):
        n=s.n;w=s.num()
        for a in range(0,n):
            for b in range(0,n):
                hi=min(a,b)
                pre=[-act]+([-u[a]] if a else [])+([-v[b]] if b else [])
                for k in range(1,hi+1): s.s.add_clause(pre+[-s.g(a,b,k),w[k]])
                pre=[-act]+([u[a+1]] if a+1<n else [])+([v[b+1]] if b+1<n else [])
                for k in range(1,n):
                    s.s.add_clause(pre+([s.g(a,b,k)] if k<=hi else [])+[-w[k]])
        return w
    def test(s,Q,PA,L):
        act=s.new(); lv=[s.num() for _ in range(L)]
        for i in range(L-1):
            for k in range(1,s.n): s.s.add_clause([-act,-lv[i][k],lv[i+1][k]])
        def val(P):
            P=[t for t in P if t<L]
            w=lv[P[0]]
            for t in P[1:]: w=s.prod(w,lv[t],act)
            return w
        q=val(Q)
        for P in PA:
            p=val(P)
            # p<q : exists k: q>=k and not p>=k
            z=[s.new() for _ in range(1,s.n)]; s.s.add_clause([-act]+z)
            for k in range(1,s.n): s.s.add_clause([-act,-z[k-1],q[k]]); s.s.add_clause([-act,-z[k-1],-p[k]])
        r=s.s.solve(assumptions=[act]); out=None
        if r:
            m=set(l for l in s.s.get_model() if l>0); f=lambda v:max([k for k in range(1,s.n) if v[k] in m],default=0)
            out=dict(lv=[f(v) for v in lv],Q=f(q),T=[[max([k for k in range(1,min(x,y)+1) if s.g(x,y,k) in m],default=0) for y in range(s.n)] for x in range(s.n)])
        s.s.add_clause([-act]); return out
def families(m,L,size):
    PR=[p for p in itertools.combinations_with_replacement(range(L+1),m)]; cnt=np.array([[sum(x<=t for x in p) for t in range(L)] for p in PR])
    D=12; W=[w for w in itertools.product(range(1,D),repeat=size) if sum(w)==D]; W=np.array(W)/D; out=[]
    dom=lambda i,j:(cnt[i]<=cnt[j]).all()
    for qi,Q in enumerate(PR):
        cand=[i for i in range(len(PR)) if not dom(i,qi)]; got=[]
        for c in itertools.combinations(cand,size):
            if any(dom(a,b) for a in c for b in c if a!=b): continue
            if ((W@cnt[list(c)])<=cnt[qi]+1e-9).all(1).any():
                got.append(c)
        # keep minimal-strength: drop families whose every proof can be weakened to another family
        G=set(got)
        for c in got:
            weak=any(d!=c and all(any(dom(p,r) for p in c) for r in d) for d in G)
            if not weak: out.append((Q,[PR[i] for i in c]))
    return out
if __name__=='__main__':
    m,L,size,n=map(int,sys.argv[1:5]); t=time.time(); F=families(m,L,size); print(m,L,size,'families',len(F),round(time.time()-t),flush=True)
    C=Chain(n); k=0
    for Q,PA in F:
        r=C.test(Q,PA,L); k+=1
        if r:
            print('FOUND',Q,PA,r['lv'],r['Q']); [print(x) for x in r['T']]; break
        if time.time()-t>105: break
    print('tested',k,'of',len(F),round(time.time()-t))
