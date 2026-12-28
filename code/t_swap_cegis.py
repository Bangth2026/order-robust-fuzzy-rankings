"""k relations used twice each: complete search for a swap-free set F (Theorem S1) whose complement N has 0 in its mixture region, i.e. no
scale u>=0 gives u.v>0 for all v in N. Alternates a SAT solver (F) and a linear programme (u). usage: t_swap_cegis.py k seconds [seed]"""
import itertools,sys,time,random,pickle,numpy as np
from pysat.solvers import Cadical153
from scipy.optimize import linprog
k=int(sys.argv[1]);lim=float(sys.argv[2]); random.seed(int(sys.argv[3]) if len(sys.argv)>3 else 0); t0=time.time()
V=list(itertools.product((-1,0,1),repeat=k)); F={v:i+1 for i,v in enumerate(V)}; A=np.array(V,float); S=Cadical153(); S.add_clause([F[(0,)*k]])
for v in V:
    for r in range(k):
        if v[r]<1: S.add_clause([-F[v[:r]+(v[r]+1,)+v[r+1:]],F[v]])
        if v[r]==0 and r+1<k: pass
# symmetry: relations ordered by F-behaviour of unit exchanges (r cheaper than r+1): (.., 1 at r, -1 at r+1) in F
for r in range(k-1): e=[0]*k; e[r]=1;e[r+1]=-1; S.add_clause([F[tuple(e)]])
D={}
for a,b in itertools.combinations_with_replacement(V,2): D.setdefault(tuple(x+y for x,y in zip(a,b)),[]).append((F[a],F[b]))
if k<=5:
    for L in D.values():
        for z in L:
            for o in L:
                if z!=o: S.add_clause([-z[0],-z[1],o[0],o[1]])
it=0;lz=0
while time.time()-t0<lim:
    if not S.solve(): print(k,'no such set exists',it,round(time.time()-t0)); break
    m=[False]+[l>0 for l in S.get_model()]
    if k>5:
        bad=[]
        for L in D.values():
            I=[z for z in L if m[z[0]] and m[z[1]]]; O=[z for z in L if not m[z[0]] and not m[z[1]]]
            if I and O: bad.append((random.choice(I),random.choice(O)))
        if bad:
            lz+=1
            for z,o in bad: S.add_clause([-z[0],-z[1],o[0],o[1]])
            continue
    it+=1; N=[i for i,v in enumerate(V) if not m[F[v]]]
    r=linprog(np.r_[np.zeros(k),-1],A_ub=np.c_[-A[N],np.ones(len(N))],b_ub=np.zeros(len(N)),bounds=[(0,1)]*k+[(None,1)],method='highs')
    if -r.fun<1e-9: 
        print(k,'FOUND',it,round(time.time()-t0)); pickle.dump([v for v in V if m[F[v]]],open(f'../results/cegis_{k}.pkl','wb')); break
    u=r.x[:k]; c=[-F[v] for i,v in enumerate(V) if A[i]@u<=1e-9]; S.add_clause(c)
    if it%200==0: print(it,lz,round(time.time()-t0),flush=True)
else: print(k,'time',it)
