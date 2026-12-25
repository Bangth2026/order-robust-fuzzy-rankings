"""Certificate for Theorem 6(a), five relations used twice each. Rebuilds the search with integer scales that are checked exactly, writes the
final clause set in DIMACS form and the list of excluding scales, and refutes the clause set with three solvers."""
import itertools,sys,json,time,numpy as np
from pysat.solvers import Solver
from scipy.optimize import linprog
k=int(sys.argv[1]); out=sys.argv[2]; V=list(itertools.product((-1,0,1),repeat=k)); F={v:i+1 for i,v in enumerate(V)}; A=np.array(V,dtype=np.int64); cl=[[F[(0,)*k]]]
for v in V:
    for r in range(k):
        if v[r]<1: cl.append([-F[v[:r]+(v[r]+1,)+v[r+1:]],F[v]])
for r in range(k-1): e=[0]*k; e[r]=1;e[r+1]=-1; cl.append([F[tuple(e)]])
D={}
for a,b in itertools.combinations_with_replacement(V,2): D.setdefault(tuple(x+y for x,y in zip(a,b)),[]).append((F[a],F[b]))
seen=set()
for L in D.values():
    for z in L:
        for o in L:
            if z!=o:
                c=tuple(sorted({-z[0],-z[1],o[0],o[1]}))
                if c not in seen: seen.add(c); cl.append(list(c))
n0=len(cl); S=Solver(name='cadical153',bootstrap_with=cl); scales=[]; t=time.time()
while S.solve():
    m=S.get_model(); N=[i for i in range(len(V)) if m[i]<0]
    r=linprog(np.r_[np.zeros(k),-1],A_ub=np.c_[-A[N],np.ones(len(N))],b_ub=np.zeros(len(N)),bounds=[(0,1)]*k+[(None,1)],method='highs'); assert -r.fun>1e-9,'mixture found'
    for q in itertools.chain(range(1,200),(10**3,10**4,10**6)):
        u=np.rint(r.x[:k]*q).astype(np.int64)
        if (A[N]@u>0).all(): break
    else: raise SystemExit('no integer scale')
    scales.append(u.tolist()); c=[-F[v] for i,v in enumerate(V) if A[i]@u<=0]; cl.append(c); S.add_clause(c)
print('k',k,'variables',len(V),'structural clauses',n0,'scales',len(scales),'largest entry',max(map(max,scales)),round(time.time()-t))
json.dump(scales,open(out+'.scales.json','w'))
with open(out+'.cnf','w') as f: f.write(f'p cnf {len(V)} {len(cl)}\n'); f.writelines(' '.join(map(str,c))+' 0\n' for c in cl)
for s in('cadical153','glucose4','minisat22'):
    with Solver(name=s,bootstrap_with=cl,with_proof=(s=='glucose4')) as X:
        print(s,X.solve())
        if s=='glucose4': P=X.get_proof(); open(out+'.drat','w').write('\n'.join(P)+'\n'); print('proof lines',len(P))
