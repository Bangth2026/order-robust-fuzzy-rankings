"""Theorem S1: decide by the swap criterion whether some t-norm ranks Q above all proofs of a family.
usage: t_criterion.py pattern file_with_families   (labels: position in the sorted degrees of Q within each relation)"""
import itertools,sys
from pysat.solvers import Cadical153
def shapes(M,sz): return list(itertools.product(*[list(itertools.combinations_with_replacement(range(m),j)) for m,j in zip(M,sz)]))
mul=lambda x,y:tuple(tuple(sorted(a+b)) for a,b in zip(x,y))
def solver(M):
    V=shapes(M,M); F={v:i+1 for i,v in enumerate(V)}; S=Cadical153(); n=0
    for v in V:                                   # raising one degree keeps a product in F
        for r,p in enumerate(v):
            for i,d in enumerate(p):
                if d+1<M[r]: w=v[:r]+(tuple(sorted(p[:i]+(d+1,)+p[i+1:])),)+v[r+1:]; S.add_clause([-F[v],F[w]])
    for sz in itertools.product(*[range(m+1) for m in M]):
        co=tuple(m-j for m,j in zip(M,sz))
        if sz>co: continue
        X,Y=shapes(M,sz),shapes(M,co)
        for x,x2 in itertools.combinations(X,2):
            for y,y2 in itertools.permutations(Y,2):
                S.add_clause([-F[mul(x,y)],-F[mul(x2,y2)],F[mul(x2,y)],F[mul(x,y2)]]); n+=1
    return S,F,n
if __name__=='__main__':
    M=[int(z) for z in sys.argv[1].split(',')]; S,F,n=solver(M); print(M,'products',len(F),'swap clauses',n)
    fam=[eval(l) for l in open(sys.argv[2]) if l.startswith('  ')]; Q=tuple(tuple(range(m)) for m in M); bad=[]
    for i,f in enumerate(fam):
        if S.solve(assumptions=[F[Q]]+[-F[tuple(tuple(p) for p in z)] for z in f]): bad.append(i)
    print('families',len(fam),'violated by some t-norm:',len(bad)); [print('  ',fam[i]) for i in bad]
