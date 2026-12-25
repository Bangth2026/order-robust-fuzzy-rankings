"""Proof search in ordered monoids for patterns of relations used twice each. Monomials with at most two links per relation.
Closes the relation under transitivity, multiplication, and 'uw>vw implies u>v'. A strict loop contradicts Q > every proof."""
import itertools,numpy as np,sys
def prove(k,F):
    opt=[(x,y) for x in range(3) for y in range(3) if x+y<=2]; mons=list(itertools.product(opt,repeat=k)); idx={m:i for i,m in enumerate(mons)}; N=len(mons)
    R=np.eye(N,dtype=bool); S=np.zeros((N,N),bool); sh=[]
    def bump(m,r,s): 
        e=list(m[r]); e[s]+=1; return idx.get(m[:r]+(tuple(e),)+m[r+1:])
    one=idx[((0,0),)*k]
    for r in range(k):
        for s in(0,1):
            z=[(i,bump(m,r,s)) for i,m in enumerate(mons)]; z=[p for p in z if p[1] is not None]; sh.append((np.array([p[0] for p in z]),np.array([p[1] for p in z])))
            R[one,bump(mons[one],r,s)]=1
        R[bump(mons[one],r,1),bump(mons[one],r,0)]=1
    ex=lambda p:idx[tuple((q.count(0),q.count(1)) for q in p)]
    Q=idx[((1,1),)*k]
    for p in F: S[Q,ex(p)]=1
    while True:
        o=(R.sum(),S.sum()); R|=S
        for s,t in sh: R[np.ix_(t,t)]|=R[np.ix_(s,s)]
        f=R.astype(np.float32); R=(f@f)>0; f=R.astype(np.float32); S=(f@S.astype(np.float32)@f)>0
        for s,t in sh: S[np.ix_(s,s)]|=S[np.ix_(t,t)]
        if S.diagonal().any(): return True
        if (R.sum(),S.sum())==o: return False
if __name__=='__main__':
    F=[eval(l) for l in open(sys.argv[1]) if l.startswith('  ')]
    for i,f in enumerate(F): print(i,len(f),'proved' if prove(len(f[0]),f) else 'open',flush=True)
