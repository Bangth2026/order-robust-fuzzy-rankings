"""Degree 1 (Proposition after Theorem 5). Five links, largest degree of Q equal to 1. Products are padded with 1 to L links;
an exchange-consistent set must exist for every L. Reports how many of the 80 minimal families still have such a set."""
import sys,time
from t_criterion import solver,shapes
fam=[eval(l) for l in open(sys.argv[1]) if l.startswith('  ')]
import itertools; from pysat.solvers import Cadical153
def run(L,m=5):
    V={p:i+1 for i,p in enumerate(itertools.combinations_with_replacement(range(m),L))}; S=Cadical153(); mul=lambda a,b:tuple(sorted(a+b)); pad=lambda p:tuple(sorted(tuple(p)+(m-1,)*(L-len(p))))
    for v in V:
        for i,d in enumerate(v):
            if d+1<m: S.add_clause([-V[v],V[tuple(sorted(v[:i]+(d+1,)+v[i+1:]))]])
    for k in range(1,L//2+1):
        X=list(itertools.combinations_with_replacement(range(m),k)); Y=list(itertools.combinations_with_replacement(range(m),L-k))
        for x,x2 in itertools.combinations(X,2):
            for y,y2 in itertools.permutations(Y,2): S.add_clause([-V[mul(x,y)],-V[mul(x2,y2)],V[mul(x2,y)],V[mul(x,y2)]])
    return [i for i,f in enumerate(fam) if S.solve(assumptions=[V[pad(range(m))]]+[-V[pad(p[0])] for p in f])]
for L in (5,6,7):
    t=time.time(); r=run(L); print('links',L,'families with a set',len(r),r,'%.0fs'%(time.time()-t),flush=True)
