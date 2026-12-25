"""E28: Table 4 with a lower limit on the number of answers (Supplement S1, Table S1g). usage: e28.py graph queries seed low"""
import sys,json; from sampler import *
n,NQ,seed,low=sys.argv[1],int(sys.argv[2]),int(sys.argv[3]),int(sys.argv[4]); rng=np.random.default_rng([seed,low]); s=Sampler(n,rng); G=s.G; k=10
U=scales(G.K,G.u0,None,200,rng); res=open(f'../results/e28_{n}_{seed}.jsonl','w')
def sumdom(C,off,a,b): return all((C[off[a]:off[a+1]]>=q-1e-9).all(1).any() for q in C[off[b]:off[b+1]])
for tp in('2p','3p','2i','pi'):
    for q,A,ts,V,off,c0,rows in s.kept(tp,NQ,lo=low):
        out,_,mix=cert_query(G,A,k,None,U,rows)[4:]; assert mix==0
        T=lambda a,b:abs(c0[a]-c0[b])<=1e-9 and all((V[off[b]:off[b+1]]>=p).all(1).any() for p in V[off[a]:off[a+1]])
        nc=(out!=1).sum(1); tie=np.array([sum(T(a,b) for b in np.flatnonzero(out[i]==1) if b!=a) for i,a in enumerate(rows)])
        C=np.cumsum(G.lv[V],1); no=[];tc=[]
        for i,a in enumerate(rows):
            M=[b==a or out[i,b]==1 or sumdom(C,off,a,b) for b in range(len(ts))]; no.append(len(ts)-sum(M)); tc.append(sum(sumdom(C,off,b,a) for b in range(len(ts)) if M[b] and b!=a and c0[b]<=c0[a]+1e-9))
        no,tc=np.array(no),np.array(tc)
        res.write(json.dumps(dict(ds=n,tp=tp,seed=seed,q=repr([(int(h),[int(z) for z in rs]) for h,rs in sorted(q,key=repr)]),n=len(A),top=len(rows),cert=float((nc<k).mean()),strict=float((nc+tie<k).mean()),cvx=float((no<k).mean()),cvx_strict=float((no+tc<k).mean())))+'\n')
json.dump([dict(ds=n,seed=seed,**c) for c in s.log],open(f'../results/e28_rej_{n}_{seed}.json','w')); print(n,seed,[dict(c) for c in s.log])
