"""Check of e36.py: on random graphs with 22 entities and random scores its labels are compared with an exhaustive comparison of all proofs."""
import sys,os,tempfile,collections,numpy as np; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__))); import e36
os.chdir(tempfile.mkdtemp())
rng=np.random.default_rng(1); os.makedirs('data/lp',exist_ok=True); os.makedirs('x',exist_ok=True)
N,R,d=22,3,6
tr=np.array([(rng.integers(N),rng.integers(R),rng.integers(N)) for _ in range(120)])
np.savez('data/lp/toy.npz',e=rng.normal(size=(N,2*d)).astype('f'),r=rng.normal(size=(2*R,2*d)).astype('f'),train=tr,valid=tr[:5],test=tr[5:30])
os.chdir('x'); bad=0;n=0;st=collections.Counter()
for cal in('sigmoid','softmax'):
    P=e36.Predictor('toy',cal); P.F=P.full; P.start=collections.defaultdict(list); P.into=collections.defaultdict(list)
    for (h,r),ts in sorted(P.full.items()):
        P.start[h].append(r)
        for t in sorted(ts): P.into[t].append((h,r))
    M=[P.matrix(r).T.astype(float).copy() for r in range(R)]
    for tp in('i2','p2','pi','p3'):
        for _ in range(12):
            q=None
            while not q: q=e36.draw(P,tp,rng)
            for k in(3,):
                r=e36.label(P,q,tp,k)
                if r is None: continue
                # brute force
                rs=q[0][1]; h=q[0][0]; pr={}
                for t in range(N):
                    if t in [x for x,_ in q]: continue
                    if tp=='i2': L=[(M[rs[0]][h,t],M[q[1][1][0]][q[1][0],t])]
                    elif tp=='p2': L=[(M[rs[0]][h,m],M[rs[1]][m,t]) for m in range(N)]
                    elif tp=='pi': L=[(M[rs[0]][h,m],M[rs[1]][m,t],M[q[1][1][0]][q[1][0],t]) for m in range(N)]
                    else: L=[(M[rs[0]][h,m],M[rs[1]][m,o],M[rs[2]][o,t]) for m in range(N) for o in range(N)]
                    pr[t]=-np.sort(-np.array(L),1)
                s={t:x.sum(1).min() for t,x in pr.items()}
                for cv,l in((0,'all'),(1,'cvx')):
                    K={t:(np.cumsum(-np.expm1(-x),1) if cv else x) for t,x in pr.items()}
                    dom=lambda a,b,e=1e-11: all((K[a]<=y+e).all(1).any() for y in K[b])
                    for a,c,sr in zip(r['a'],r[l+'_cert'],r[l+'_strict']):
                        nc=[b for b in pr if b!=a and not dom(a,b)]; ti=[b for b in pr if b!=a and dom(a,b) and dom(b,a)]
                        n+=1; g=int(len(nc)<k); g2=int(len(nc)+len(ti)<k); bad+=(g!=c)+(g2!=sr)
                    assert set(r['a'])=={t for t in s if sum(v<s[t]*(1-1e-6)-1e-12 for v in s.values())<k}
print('answers',n,'wrong',bad)
