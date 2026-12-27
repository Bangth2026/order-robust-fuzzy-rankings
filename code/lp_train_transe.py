"""Trains the second link predictor of Section 6.3: TransE, score(h,r,t) = -|h + r - t| with the Euclidean norm, reciprocal relations, cross entropy over all
entities, Adagrad. The links and their numbering are taken from the file of lp_train.py, so both predictors see the same data. Plain numpy, runs on a CPU.
usage: lp_train_transe.py name rank epochs rate     reads ../data/lp/name.npz; writes ../data/lp/name_transe.npz and ../results/e36_train_name_transe.json"""
import sys,json,time,collections,numpy as np
name,d,EP,LR=sys.argv[1],int(sys.argv[2]),int(sys.argv[3]),float(sys.argv[4]); BS=1000; f32=np.float32
z=np.load(f'../data/lp/{name}.npz'); X={s:z[s] for s in('train','valid','test')}; N=len(z['e']); M=len(z['r'])//2
rec=lambda x:np.vstack([x,np.c_[x[:,2],x[:,1]+M,x[:,0]]])
rng=np.random.default_rng(0); e=(rng.normal(size=(N,d))*.1).astype(f32); r=(rng.normal(size=(2*M,d))*.1).astype(f32); ge=np.full_like(e,1e-10); gr=np.full_like(r,1e-10)
def dist(Q,e): return np.sqrt(np.maximum((Q*Q).sum(1)[:,None]+(e*e).sum(1)[None]-2*(Q@e.T),1e-6))
known=collections.defaultdict(set)
for x in X.values():
    for h,q,t in rec(x): known[h,q].add(t)
def mrr(x):
    x=rec(x); rk=[]
    for i in range(0,len(x),BS):
        b=x[i:i+BS]; S=-dist(e[b[:,0]]+r[b[:,1]],e)
        for s,(h,q,t) in zip(S,b): v=s[t]; s[list(known[h,q])]=-np.inf; rk.append(1+(s>v).sum()+(s==v).sum()/2)
    rk=np.array(rk); return dict(mrr=float((1/rk).mean()),hits10=float((rk<=10).mean()))
A=rec(X['train']); t0=time.time(); log=[]; best=None
for ep in range(EP):
    p=rng.permutation(len(A)); L=0
    for i in range(0,len(A),BS):
        b=A[p[i:i+BS]]; n=len(b); Q=e[b[:,0]]+r[b[:,1]]; D=dist(Q,e); P=-D; P-=P.max(1,keepdims=True); np.exp(P,out=P); P/=P.sum(1,keepdims=True)
        L-=np.log(np.maximum(P[np.arange(n),b[:,2]],1e-30)).sum(); P[np.arange(n),b[:,2]]-=1; P/=n; P/=D            # derivative of the loss by the score, over the distance
        g=P@e-P.sum(1,keepdims=True)*Q; G=P.T@Q-P.sum(0)[:,None]*e; H=np.zeros_like(r); np.add.at(G,b[:,0],g); np.add.at(H,b[:,1],g)
        ge+=G*G; e-=LR*G/np.sqrt(ge); gr+=H*H; r-=LR*H/np.sqrt(gr)
    if ep%4==3 or ep==EP-1:
        v=mrr(X['valid']); log.append(dict(epoch=ep+1,loss=float(L/len(A)),**v)); print(name,log[-1],round(time.time()-t0),flush=True)
        if best is None or v['mrr']>best[0]: best=(v['mrr'],ep+1,e.copy(),r.copy())
_,ep,e,r=best; t=mrr(X['test']); np.savez(f'../data/lp/{name}_transe.npz',e=e,r=r,**X)
json.dump(dict(name=name,entities=N,relations=M,rank=d,epochs=ep,batch=BS,rate=LR,valid=log,test=t),open(f'../results/e36_train_{name}_transe.json','w'),indent=1); print(name,'epoch',ep,'test',t)
