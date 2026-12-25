"""Theorem 6. For k relations used twice each: is there a monotone, swap-free set F of vectors in {-1,0,1}^k with 0 in F and t vectors
outside F that sum to 0? (v_r=+1: two links of the lower degree, -1: two of the higher, 0: one of each.)  usage: t_swap.py k t"""
import itertools,sys,time,random
from pysat.solvers import Cadical153
from pysat.card import CardEnc
k,t=int(sys.argv[1]),int(sys.argv[2]); t0=time.time()
V=list(itertools.product((-1,0,1),repeat=k)); F={v:i+1 for i,v in enumerate(V)}; c=[len(V)]
def new(): c[0]+=1; return c[0]
S=Cadical153(); S.add_clause([F[(0,)*k]])
for v in V:
    for r in range(k):
        if v[r]<1: w=v[:r]+(v[r]+1,)+v[r+1:]; S.add_clause([-F[w],F[v]])   # more low links: weaker
P=[]
for j in range(t):
    X=[(new(),new(),new()) for _ in range(k)]                              # -1,0,1
    for a in X:
        S.add_clause(list(a)); [S.add_clause([-p,-q]) for p,q in itertools.combinations(a,2)]
    P.append(X)
    for v in V: S.add_clause([-X[r][v[r]+1] for r in range(k)]+[-F[v]])
for r in range(k):                                                         # number of +1 equals number of -1: counter
    cur={0:None}
    st={(0,0):None}; prev={0:0}
    lits={0:new()}; S.add_clause([lits[0]])
    for j in range(t):
        nx={s:new() for s in range(-j-1,j+2) if abs(s)<=t-j-1}
        for s,l in lits.items():
            for z in(-1,0,1):
                if s+z in nx: S.add_clause([-l,-P[j][r][z+1],nx[s+z]])
                else: S.add_clause([-l,-P[j][r][z+1]])
        lits=nx
# lazy swap clauses: F(v1)&F(v2) -> F(v3)|F(v4) whenever v1+v2=v3+v4
def viol(model):
    IN=[v for v in V if model[F[v]]]; OUT=[v for v in V if not model[F[v]]]; s={}; res=[]
    for i,a in enumerate(IN):
        for b in IN[i:]: s.setdefault(tuple(x+y for x,y in zip(a,b)),(a,b))
    for i,a in enumerate(OUT):
        for b in OUT[i:]:
            z=s.get(tuple(x+y for x,y in zip(a,b)))
            if z: res.append((z,(a,b)))
    return res
def lemma(z,o): S.add_clause([-F[z[0]],-F[z[1]],F[o[0]],F[o[1]]])
if k<=4 or len(sys.argv)>3:
    D={}
    for a,b in itertools.combinations_with_replacement(V,2): D.setdefault(tuple(x+y for x,y in zip(a,b)),[]).append((a,b))
    n=0
    for L in D.values():
        for z in L:
            for o in L:
                if z!=o: lemma(z,o); n+=1
    print('clauses',n,flush=True)
it=0
while True:
    if not S.solve(): print(k,t,'none',it,round(time.time()-t0)); break
    m=[False]+[l>0 for l in S.get_model()]; vv=viol(m); it+=1
    if not vv:
        print(k,t,'FOUND',it,round(time.time()-t0)); fam=[tuple([-1,0,1][[m[l] for l in X[r]].index(True)] for r in range(k)) for X in P]; print(sorted(fam)); print('F',sum(m[F[v]] for v in V)); import pickle; pickle.dump((fam,[v for v in V if m[F[v]]]),open(f'../results/swap_{k}.pkl','wb')); break
    random.shuffle(vv)
    for z,o in vv[:20000]: lemma(z,o)
    if time.time()-t0>550: print('time',it);break
