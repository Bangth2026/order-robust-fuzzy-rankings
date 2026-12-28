"""Trains the link predictor of Section 6.3: ComplEx with reciprocal relations, cross entropy over all entities and the weighted N3 penalty
(Lacroix et al., 2018), Adagrad. Plain numpy, runs on a CPU. Reports the filtered mean reciprocal rank on the validation and test links.
usage: lp_train.py name folder rank epochs penalty [seed [tag]]     name=fb15k237|codexm; folder holds {train,valid,test}.txt; writes ../data/lp/name.npz and ../results/e36_train_name.json
With a seed other than 0 the links and their numbering are read from the file of seed 0 (folder is ignored) and _s<seed> is added to both names.
With a tag, for a run with other settings, the links are read from the same file and _<tag> is added; the vectors are saved at every validation."""
import sys,os,json,time,collections,numpy as np
name,src,d,EP,lam=sys.argv[1],sys.argv[2],int(sys.argv[3]),int(sys.argv[4]),float(sys.argv[5]); BS=1000; LR=.1; f32=np.float32
SEED=int(sys.argv[6]) if len(sys.argv)>6 else 0; TAG=(f'{name}_s{SEED}' if SEED else name)+(f'_{sys.argv[7]}' if len(sys.argv)>7 else '')
if TAG!=name:
    z=np.load(f'../data/lp/{name}.npz'); X={s:z[s] for s in('train','valid','test')}; N,M=len(z['e']),len(z['r'])//2
else:
    T={s:[l.rstrip('\n').split('\t') for l in open(f'{src}/{s}.txt')] for s in('train','valid','test')}
    E={e:i for i,e in enumerate(sorted({z for x in T['train'] for z in(x[0],x[2])}))}; R={r:i for i,r in enumerate(sorted({x[1] for x in T['train']}))}
    X={s:np.array([(E[h],R[r],E[t]) for h,r,t in x if h in E and t in E and r in R]) for s,x in T.items()}; N,M=len(E),len(R)
rec=lambda x:np.vstack([x,np.c_[x[:,2],x[:,1]+M,x[:,0]]])
rng=np.random.default_rng(SEED); e=(rng.normal(size=(N,2*d))*1e-2).astype(f32); r=(rng.normal(size=(2*M,2*d))*1e-2).astype(f32); ge=np.full_like(e,1e-10); gr=np.full_like(r,1e-10)
def query(h,q):                                          # score(h,q,.) = query(h,q) @ e.T
    a,b,c,z=h[:,:d],h[:,d:],q[:,:d],q[:,d:]; return np.hstack([a*c-b*z,a*z+b*c])
def back(g,o):                                           # gradient of sum(g*query(h,q)) in h for o=q, and in q for o=h
    a,b,c,z=g[:,:d],g[:,d:],o[:,:d],o[:,d:]; return np.hstack([a*c+b*z,-a*z+b*c])
def n3(x):                                               # sum of |complex entry|^3 and its gradient
    m=np.sqrt(x[:,:d]**2+x[:,d:]**2); return 3*np.hstack([m,m])*x
known=collections.defaultdict(set)
for x in X.values():
    for h,q,t in rec(x): known[h,q].add(t)
def mrr(x):
    x=rec(x); rk=[]
    for i in range(0,len(x),BS):
        b=x[i:i+BS]; S=query(e[b[:,0]],r[b[:,1]])@e.T
        for s,(h,q,t) in zip(S,b): v=s[t]; s[list(known[h,q])]=-np.inf; rk.append(1+(s>v).sum()+(s==v).sum()/2)
    rk=np.array(rk); return dict(mrr=float((1/rk).mean()),hits10=float((rk<=10).mean()))
def save(): os.makedirs('../data/lp',exist_ok=True); np.savez(f'../data/lp/{TAG}.npz',e=e,r=r,**X)
A=rec(X['train']); t0=time.time(); log=[]
for ep in range(EP):
    p=rng.permutation(len(A)); L=0
    for i in range(0,len(A),BS):
        b=A[p[i:i+BS]]; n=len(b); h,q,t=e[b[:,0]],r[b[:,1]],e[b[:,2]]; Q=query(h,q); P=Q@e.T; P-=P.max(1,keepdims=True); np.exp(P,out=P); P/=P.sum(1,keepdims=True)
        L-=np.log(np.maximum(P[np.arange(n),b[:,2]],1e-30)).sum(); P[np.arange(n),b[:,2]]-=1; P/=n
        G=P.T@Q; g=P@e; H=np.zeros_like(r); np.add.at(G,b[:,0],back(g,q)+lam/n*n3(h)); np.add.at(G,b[:,2],lam/n*n3(t)); np.add.at(H,b[:,1],back(g,h)+lam/n*n3(q))
        ge+=G*G; e-=LR*G/np.sqrt(ge); gr+=H*H; r-=LR*H/np.sqrt(gr+1e-20)
    if ep%4==3 or ep==EP-1: v=mrr(X['valid']); log.append(dict(epoch=ep+1,loss=float(L/len(A)),**v)); print(name,log[-1],round(time.time()-t0),flush=True); TAG==name or save()
save()
json.dump(dict(name=name,seed=SEED,entities=N,relations=M,links={s:len(x) for s,x in X.items()},rank=d,epochs=EP,penalty=lam,batch=BS,rate=LR,valid=log,test=mrr(X['test'])),open(f'../results/e36_train_{TAG}.json','w'),indent=1)
print(name,'test',mrr(X['test']))
