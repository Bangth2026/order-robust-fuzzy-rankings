"""Theorem 6: the lists of minimal families are complete.
Claim: a set S of products implies Q only if S contains a listed family up to raising degrees. Every S without a listed family
must be beaten by Q under some scale. The solver proposes S; a scale with integer increments, checked in integers, beats S;
then every subset of what that scale beats is excluded. UNSAT means that the list is complete.
usage: t_complete.py pattern file_with_families [prefix]   (prefix: write clauses and refutation for t_check_rup.py prefix)"""
import itertools,sys,time
import numpy as np
from fractions import Fraction
from scipy.optimize import linprog
from pysat.solvers import Cadical153
from t_criterion import shapes
M=[int(z) for z in sys.argv[1].split(',')]; V=shapes(M,M); Q=tuple(tuple(range(m)) for m in M); id_={v:i for i,v in enumerate(V)}
fam=[eval(l) for l in open(sys.argv[2]) if l.startswith('  ')]; fam=[[tuple(tuple(p) for p in z) for z in f] for f in fam]
# cost vector of a product: number of degrees at or below each level, so cost = sum of increments (increments >= 0)
def cnt(v): return [sum(d<=l for d in p) for p,m in zip(v,M) for l in range(m)]
C=np.array([cnt(v) for v in V]); q=np.array(cnt(Q)); D=C-q        # Q beats v strictly under u>=0 iff D[v]@u>0
ge=lambda v,w: all(a>=b for x,y in zip(v,w) for a,b in zip(x,y))  # v at least as high as w, link by link
up={v:[i for i,w in enumerate(V) if ge(w,v)] for v in V}
def perms(f):                                                    # families are listed up to renaming relations of equal use
    out=set()
    for p in itertools.permutations(range(len(M))):
        if all(M[p[i]]==M[i] for i in range(len(M))): out.add(tuple(sorted(tuple(z[p[i]] for i in range(len(M))) for z in f)))
    return out
F=sorted({g for f in fam for g in perms(f)}|{(Q,)}); aux=itertools.count(len(V)+1); S=Cadical153(); y={}; CL=[]; _a=S.add_clause
def add(c): CL.append(list(c)); _a(c)
for v in {v for f in F for v in f}:                              # y[v]: S contains a product at least as high as v
    y[v]=next(aux); [add([-(i+1),y[v]]) for i in up[v]]
for f in F: add([-y[v] for v in f])
for f in F:                                                      # each family really implies Q: exact weights
    A=np.array([D[id_[v]] for v in f]).T; r=linprog(np.zeros(len(f)),A_ub=A,b_ub=np.zeros(len(A)),A_eq=[[1]*len(f)],b_eq=[1])
    w=[Fraction(x).limit_denominator(200) for x in r.x]; assert sum(w)==1 and min(w)>=0 and all(sum(a*b for a,b in zip(w,map(int,row)))<=0 for row in A),f
n=0; t=time.time(); top=0
while S.solve():
    m=S.get_model(); s=[i for i in range(len(V)) if m[i]>0]
    if not s: s=[0]
    A=D[s]; r=linprog(np.ones(A.shape[1]),A_ub=-A,b_ub=-np.ones(len(A)),bounds=(0,None)); assert r.status==0,('missing family',[V[i] for i in s])
    for k in range(1,400):
        u=np.rint(r.x*k).astype(int)
        if (A@u>0).all(): break
    else: raise SystemExit('rounding failed')
    top=max(top,u.max()); add([int(i)+1 for i in np.flatnonzero(D@u<=0)]); n+=1
    if time.time()-t>540: raise SystemExit(f'time limit after {n}')
print(M,'products',len(V),'families',len(fam),'with renaming',len(F)-1,'scales',n,'largest increment',top,'complete; %.0fs'%(time.time()-t))
if len(sys.argv)>3:
    from pysat.solvers import Solver
    with Solver(name='glucose4',bootstrap_with=CL,with_proof=True) as X:
        assert not X.solve(); P=X.get_proof(); open(sys.argv[3]+'.drat','w').write('\n'.join(P)+'\n')
    nv=max(abs(x) for c in CL for x in c); open(sys.argv[3]+'.cnf','w').write(f'p cnf {nv} {len(CL)}\n'+'\n'.join(' '.join(map(str,c))+' 0' for c in CL)+'\n')
