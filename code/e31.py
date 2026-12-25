"""E31: certified share when every relation has its own scale: link-by-link dominance (exact by Theorem 4), two links with two different relations.
Replaces e23.py, which stopped by the clock. Queries as in Supplement S1. usage: e31.py graph queries_per_shape"""
import sys,json; from sampler import *
n,NQ=sys.argv[1],int(sys.argv[2]); s=Sampler(n,np.random.default_rng(23)); k=10; R=[]
dm=lambda X,Y:all((X>=y).all(1).any() for y in Y)
for tp in('2p','2i'):
    for q,A,ts,V,off,c0,rows in s.kept(tp,NQ,ok=two):
        P=pos(s.G,q); assert len(P)==len(ts); S=[np.sort(z,1) for z in P]; o=[]
        for Z in(S,P):
            ce=st=0
            for a in rows:
                nb=ns=0
                for b in range(len(P)):
                    if a==b: continue
                    f=dm(Z[a],Z[b]); nb+=not f; ns+=(not f) or dm(Z[b],Z[a])
                    if nb>=k: break
                ce+=nb<k; st+=nb<k and ns<k
            o+=[ce/len(rows),st/len(rows)]
        R.append(dict(ds=n,tp=tp,n=len(ts),one=o[0],one_s=o[1],sep=o[2],sep_s=o[3]))
json.dump(R,open(f'../results/e31_{n}.json','w')); json.dump([dict(ds=n,**c) for c in s.log],open(f'../results/e31_rej_{n}.json','w')); d=pd.DataFrame(R); print(n,[dict(c) for c in s.log]); print(d.groupby('tp')[['one','one_s','sep','sep_s']].mean().round(3))
