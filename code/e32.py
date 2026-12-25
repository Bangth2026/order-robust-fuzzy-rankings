"""E32: noise in the degrees (Supplement S6). Replaces e20b.py, which stopped by the clock. Every link moves by up to e; do the reported answers stay
in the product top 10? usage: e32.py graph queries_per_shape"""
import sys,json; from sampler import *
n,NQ=sys.argv[1],int(sys.argv[2]); s=Sampler(n,np.random.default_rng(32)); G=s.G; k=10; W0=scales(G.K,G.u0,None,200,np.random.default_rng(3)); QS=[]
for tp in(('2p','3p') if n=='junyi' else ('2p','2i','3p')):
    for q,A,ts,V,off,c0,rows in s.kept(tp,NQ*3//2 if n=='junyi' else NQ,hi=200,first=200,prod=2000):
        cert=(cert_query(G,A,k,None,W0,rows)[4]!=1).sum(1)<k; b=np.sort(c0)[k]
        tie=np.array([(np.abs(c0-c0[a])<=1e-9).sum()-1+(c0<c0[a]-1e-9).sum()>=k for a in rows]); QS.append((q,[ts[a] for a in rows],cert,b-c0[rows],tie))
res=[]
for e in(.01,.05,.1):
    st=[[] for _ in QS]
    for d in range(6):
        y=s.x.copy(); y['w']=np.clip(y.w+np.random.default_rng(d).uniform(-e,e,len(y)),1e-3,1); H=FKG(y)
        for i,(q,tt,*_) in enumerate(QS):
            t2,V,off=pack(answers(H,q)); c=cost(H.u0,V,off); ix={t:j for j,t in enumerate(t2)}; st[i].append([(c<c[ix[t]]-1e-12).sum()<k for t in tt])
    for i,(q,tt,ce,mg,bt) in enumerate(QS):
        for a,c,m,b in zip(np.mean(st[i],0),ce,mg,bt): res.append(dict(ds=n,q=i,e=e,stay=float(a),cert=bool(c),tie=bool(b),margin=float(m),w=1/len(tt)))
json.dump(res,open(f'../results/e32_{n}.json','w')); json.dump([dict(ds=n,**c) for c in s.log],open(f'../results/e32_rej_{n}.json','w')); print(n,len(QS),[dict(c) for c in s.log])
