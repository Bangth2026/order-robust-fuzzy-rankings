import itertools,numpy as np,sys
from scipy.optimize import linprog
m=int(sys.argv[1]); PR=list(itertools.combinations_with_replacement(range(m),m)); cnt=np.array([[sum(x<=t for x in p) for t in range(m-1)] for p in PR]); q=np.arange(1,m)
und=[i for i in range(len(PR)) if not (cnt[i]<=q).all()]
# keep proofs that could be in a mixture: N(0)... all
dom=lambda i,j:(cnt[i]<=cnt[j]).all()
found=[]
for size in range(2,int(sys.argv[2])+1):
    for c in itertools.combinations(und,size):
        if any(dom(a,b) for a in c for b in c if a!=b): continue
        if any(set(f)<=set(c) for f,_ in found): continue
        A=cnt[list(c)].T
        if (A.min(1)>q).any(): continue
        r=linprog(np.zeros(size),A_ub=A,b_ub=q,A_eq=np.ones((1,size)),b_eq=[1],method='highs')
        if r.status==0: found.append((c,r.x))
S=[set(f) for f,_ in found]
out=[]
for c,w in found:
    if not any(d!=c and all(any(dom(p,r) for p in c) for r in d) for d,_ in found): out.append(([PR[i] for i in c],w.round(3)))
print(m,len(found),'minimal',len(out))
for o in out[:40]: print(o)
