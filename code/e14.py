"""E14: settling one query by path comparisons. Each answer 'path P is at least as strong as path Q' is a linear constraint on the scale,
so ScaleCert can be rerun on the scales that remain. Hidden truth: a t-norm from the Aczel-Alsina, Dombi or Yager family with random exponent."""
import sys,json,time
from fkg import *
n_=sys.argv[1]; NQ=int(sys.argv[2]); seed=int(sys.argv[3]); rng=np.random.default_rng(seed); x=load(n_); k=10; BUD=[0,2,5,10,20,40]
if n_=='ppi5k': x=pd.concat([x,x.rename(columns=dict(h='t',t='h'))]).groupby(['h','r','t'],as_index=False).w.max()
G=FKG(x); rin=collections.defaultdict(list)
for h,r in G.out: rin[h].append(r)
def query():
    while 1:
        i=rng.integers(len(x)); h,r,t=x.h.values[i],x.r.values[i],x.t.values[i]
        if t not in rin or len(G.out[(h,r)][0])>200: continue
        A=answers(G,[(h,[r,rng.choice(rin[t])])])
        if 20<=len(A)<=200: return A
def cumcount(V,L):   # number of links with level <= L[j]
    return (V[:,:,None]<=L[None,None]).sum(1).astype(float)
class Cone:
    """scales u = sum_j delta_j 1[level<=L_j], delta>=0, sum=1, subject to delta.(N_P-N_Q)<=0 for each stated comparison"""
    def __init__(s,K): s.K=K; s.C=np.zeros((0,K))
    def solve(s,c,A=None):      # min c.delta + (-z) with z <= A.delta ; returns value, delta
        K=s.K; z=A is not None
        M=s.C if not z else np.vstack([np.hstack([s.C,np.zeros((len(s.C),1))]),np.hstack([-A,np.ones((len(A),1))])])
        cc=np.append(c,-1.) if z else c; Ae=np.append(np.ones(K),0.)[None] if z else np.ones((1,K))
        r=linprog(cc,A_ub=M if len(M) else None,b_ub=np.zeros(len(M)) if len(M) else None,A_eq=Ae,b_eq=[1.],bounds=[(0,None)]*K+([(None,None)] if z else []),method='highs')
        return (None,None) if r.status!=0 else (r.fun,r.x[:K])
    def sample(s,g,old,n=120):
        ok=old[(old@s.C.T<=1e-9).all(1)] if len(s.C) else old
        if len(ok)>=n//2: return ok[-300:]
        W=[]
        for _ in range(16):
            v,d=s.solve(g.normal(size=s.K))
            if d is None: return None
            W.append(d)
        W=np.maximum(np.array(W),0); mix=g.dirichlet(np.full(len(W),.25),n); return np.vstack([ok,mix@W,W])
def run(A,hid,strat,eps,g):
    ts,V,off=pack(A); n=len(ts); L=np.unique(V); L=L[L<G.K-1]; N=cumcount(V,L); K=len(L); own=np.repeat(np.arange(n),np.diff(off)); true=cost(hid,V,off); pt=hid[V].sum(1); nom=cost(G.u0,V,off)
    co=Cone(K); S0=scales(G.K,G.u0,None,200,g); D=np.array([-np.diff(np.append(u[L],0)) for u in S0]); D/=np.maximum(D.sum(1,keepdims=True),1e-12)
    done=set(); out=[]; asked=set(); drop=0; q=0; red=lambda Z:np.minimum.reduceat(Z,off[:-1],axis=1); extra=np.zeros((0,K))
    for B in BUD:
        while q<B:
            Z=D@N.T; C=red(Z); cen=C.mean(0); rep=np.argsort(cen)[:k]; best=np.array([off[a]+np.argmin(Z.mean(0)[off[a]:off[a+1]]) for a in range(n)])
            if strat=='random': c=[(g.integers(n),g.integers(n)) for _ in range(60)]
            else:
                fr=(C[:,rep][:,:,None]>C[:,None,:]+1e-9).mean(0); c=[(rep[i],b) for i,b in np.argwhere((fr>0)&(fr<1))]
            c=[(best[a],best[b]) for a,b in c if a!=b and (best[a],best[b]) not in asked and (best[b],best[a]) not in asked and np.any(N[best[a]]!=N[best[b]])]
            q+=1
            if not c: continue
            if strat[:9]=='committee': f=[(Z[:,p]<Z[:,r]).mean() for p,r in c]; p,r=c[int(np.argmin(np.abs(np.array(f)-.5)+1e-6*g.random(len(c))))]
            elif strat=='margin': u=G.u0[V].sum(1); p,r=c[int(np.argmin([abs(u[p]-u[r]) for p,r in c]))]
            else: p,r=c[g.integers(len(c))]
            asked.add((p,r)); s=pt[p]<=pt[r]
            fl=(g.random(3)<eps).sum()>=2 if strat.endswith('3') else g.random()<eps
            if fl: s=not s
            if not s:p,r=r,p
            co.C=np.vstack([co.C,N[p]-N[r]]); D2=co.sample(g,D)
            if D2 is None: co.C=co.C[:-1]; drop+=1
            else: D=D2
        Z=D@N.T; C=red(Z); rep=np.argsort(C.mean(0))[:k] if B else np.argsort(nom)[:k]; ext=[]; c_=0; ok=0; nl=0
        for a in rep:
            bad=(C[:,[a]]>C+1e-9).any(0); bad[a]=False
            for b in np.flatnonzero(~bad):
                if bad.sum()>=k: break
                if a==b or (a,b) in done: continue
                if ext and any((N[off[a]:off[a+1]]@d).min()>(N[off[b]:off[b+1]]@d).min()+1e-9 for d in ext): bad[b]=True; continue
                for r in range(off[b],off[b+1]):
                    if any((N[p]<=N[r]).all() for p in range(off[a],off[a+1])): continue
                    v,d=co.solve(np.zeros(K),N[off[a]:off[a+1]]-N[r]); nl+=1
                    if v is None or -v>1e-8:
                        bad[b]=True; 
                        if d is not None: ext.append(np.maximum(d,0))
                        break
                else: done.add((a,b))
            z=bad.sum()<k; c_+=z; ok+=z and (true<true[a]-1e-12).sum()<k
        if ext: D=np.vstack([D,np.array(ext)])
        out.append((B,int(c_),int(ok),float(np.mean([(true<true[a]-1e-12).sum()<k for a in rep])),nl))
    return out,drop
f=dict(aa=lambda d,p:(-np.log(d))**p,dombi=lambda d,p:((1-d)/d)**p,yager=lambda d,p:(1-d)**p); R=[]; t0=time.time()
for q in range(NQ):
    A=query(); fam=list(f)[q%3]; p=float(np.exp(rng.normal(0,.7))); hid=f[fam](G.lv,p)
    for eps in(0,.1):
        for s in('random','open','margin','committee') if eps==0 else('committee','committee3'):
            o,dr=run(A,hid,s,eps,np.random.default_rng(1000*seed+q)); R.append(dict(ds=n_,q=q,fam=fam,p=p,eps=eps,s=s,n=len(A),drop=dr,o=o))
    json.dump(R,open(f'../results/e14_{n_}_{seed}.json','w'))
    if time.time()-t0>480: break
d=pd.DataFrame([dict(eps=r['eps'],s=r['s'],B=b,cert=c/10,ok=o,c=c,top=t) for r in R for b,c,o,t,_ in r['o']]); print(n_,q+1,round(time.time()-t0)); print(d.groupby(['eps','s','B']).cert.mean().unstack().round(3)); print(d.groupby(['eps','s']).apply(lambda z:(z.c-z.ok).sum(),include_groups=False)); print(d.groupby(['eps','s','B']).top.mean().unstack().round(3))
