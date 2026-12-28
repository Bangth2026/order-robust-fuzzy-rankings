"""E33 (Tables 4 and 6). Labels of top-10 answers for the queries of e1c.py, whose identifiers are in e1cq_*.jsonl, for all scales and for convex generators.
certified: fewer than k rivals are not certified one at a time (Theorems 4 and 6).
falls: some scale of the family puts k or more answers strictly above the answer. Search in three steps:
  1 random scales; 2 for all scales the critical scales of the rival proofs (Theorem 4), for convex generators all kinks max(t-d,0) and random sums of them;
  3 a mixed integer programme that looks for one scale under which k rivals win at the same time.
stays: the programme shows that no such scale exists although the answer is not certified.
usage: e33.py graph seed [map [shuffle]]   map=junyi|onet20k|cn15k|ppi5k|nl27k: first give the graph the degree distribution of another graph (labels of steps 1 to 3 are then skipped).
map=split: the graph keeps its own degrees, but equal ones are separated in random order by less than 1e-6 (Table 6, column "Own, ties split").
The order of the links by degree is kept. With shuffle the degrees are dealt to the links at random instead, also if map is the graph itself (results/e35_*, Tables 6 and S1h)."""
import sys,json,time
from scipy.optimize import milp,LinearConstraint,Bounds
from sampler import *
k=10; LIMIT=300
@nb.njit(cache=True)
def covers(C,off,A,B,e):   # out[i,j]: every proof of B[j] has a proof of A[i] that is at least as large in every column
    out=np.zeros((len(A),len(B)),nb.boolean); m=C.shape[1]
    for i in range(len(A)):
        for j in range(len(B)):
            allq=True
            for q in range(off[B[j]],off[B[j]+1]):
                ok=False
                for p in range(off[A[i]],off[A[i]+1]):
                    ok=True
                    for c in range(m):
                        if C[p,c]<C[q,c]-e: ok=False;break
                    if ok: break
                if not ok: allq=False;break
            out[i,j]=allq
    return out
def beaten(U,V,off,rows):   # for each answer in rows the largest number of answers strictly above it under one scale of U
    b=np.zeros(len(rows),int)
    for u in U:
        c=cost(u,V,off); s=np.sort(c); b=np.maximum(b,np.searchsorted(s,c[rows]-1e-9*np.maximum(1e-3,c[rows]),side='left'))
    return b
def programme(F,PA,riv):
    """F: features (cost of a proof is w.F, w>=0, sum w=1). Is there a w under which k of the rivals are strictly cheaper than all proofs PA?
    returns (gap, w); gap<=0 up to tolerance: no"""
    Q=[(j,q) for j,L in enumerate(riv) for q in L]; nw=F.shape[1]; nz=len(Q); R=[];lo=[]
    for i,(j,q) in enumerate(Q):
        d=F[PA]-F[q]; M=np.maximum(-d.min(1),0)+1      # w.d >= gap - M(1-z)
        for r in range(len(PA)):
            v=np.zeros(nw+nz+1); v[:nw]=d[r]; v[nw+i]=-M[r]; v[-1]=-1; R.append(v); lo.append(-M[r])
    A=np.zeros((len(riv)+2,nw+nz+1)); l=np.full(len(riv)+2,-np.inf); u=np.ones(len(riv)+2)
    for i,(j,q) in enumerate(Q): A[j,nw+i]=1
    A[-2,nw:nw+nz]=1; l[-2]=k; u[-2]=np.inf; A[-1,:nw]=1; l[-1]=1
    c=np.zeros(nw+nz+1); c[-1]=-1
    r=milp(c,constraints=[LinearConstraint(np.array(R),np.array(lo),np.inf),LinearConstraint(A,l,u)],integrality=np.r_[np.zeros(nw),np.ones(nz),0],
           bounds=Bounds(np.r_[np.zeros(nw+nz),-1],np.r_[np.ones(nw+nz),1]),options=dict(time_limit=LIMIT))
    if r.x is None: return (None,None) if r.status!=2 else (-1.,None)
    return (r.x[-1] if r.status==0 else None),r.x[:nw]
if __name__=='__main__':
    n,seed=sys.argv[1],int(sys.argv[2]); mp=sys.argv[3] if len(sys.argv)>3 else None; sh=sys.argv[4:]==['shuffle']
    x,G=graph(n); TOL=tol(n); rng=np.random.default_rng(1000+seed)
    if mp:
        ref=np.sort(load(n if mp=='split' else mp).w.values); w=x.w.values
        # one degree is drawn per link so that equal links of the target stay equal; ties of this graph are kept when they can be kept
        if sh: o=np.random.default_rng([seed,35]).permutation(len(w))+1
        else: o=pd.Series(w).rank(method='average').values if mp=='cn15k' else np.argsort(np.argsort(w+rng.uniform(0,1e-9,len(w))))+1
        if mp=='split' and n in DIGITS:                      # finer degrees: the links are ranked with equal degrees in random order, and the i-th highest loses i*1e-10, less than 2e-5 in all
            r_=np.empty(len(w)); r_[np.lexsort((np.random.default_rng([seed,36]).random(len(w)),-w))]=np.arange(1,len(w)+1); x=x.assign(w=w-1e-10*r_)
        elif mp=='split': x=x.assign(w=w-5e-7*np.random.default_rng([seed,36]).random(len(w)))   # degrees are multiples of 1e-6, so only equal ones change their order
        else: x=x.assign(w=ref[np.clip(((o-.5)/len(w)*len(ref)).astype(int),0,len(ref)-1)])
        if n=='ppi5k': x['w']=x.groupby([x[['h','t']].min(1),'r',x[['h','t']].max(1)]).w.transform('first')
        G=FKG(x)
    K=G.K; lv=G.lv; U1=scales(K,G.u0,None,200,rng); pe=1+rng.exponential(1,60); lc=np.clip(lv,1e-9,1)
    U2=np.array([[(-np.log(lc))**p,((1-lc)/lc)**p,(1-lc)**p][i%3] for i,p in enumerate(pe)])
    out=open(f'../results/{"e35" if sh else "e33"}_{n}_{seed}{"_"+mp if mp else ""}.jsonl','w'); t0=time.time(); C=collections.Counter()
    for line in open(f'../results/e1cq_{n}_{seed}.jsonl'):
        z=json.loads(line); A=answers(G,eval(z['q'])); ts,V,off=pack(A); N=len(ts); al=np.arange(N); W=lv[V]
        base=cost(G.u0,V,off); rows=np.flatnonzero((base[None]<base[:,None]-TOL).sum(1)<k); assert N==z['n'] and (mp or len(rows)==z['top'])
        rec=dict(ds=n,tp=z['tp'],q=z['q'],n=N,top=len(rows))
        for f,X in(('all',V.astype(float)),('cvx',np.cumsum(W,1))):
            M=covers(X,off,rows,al,TOL); T=covers(X,off,al,rows,TOL).T; nc=(~M).sum(1); cert=nc<k; tie=(M&T).sum(1)-1
            rec[f+'_cert']=float(cert.mean()); rec[f+'_strict']=float((nc+tie<k).mean())
            if mp: continue
            L=np.unique(V); lab=np.where(cert,'c','?')
            if f=='all':
                b=beaten(U1,V,off,rows); h=(b>=k); assert not (h&cert).any(); rec['all_random']=float(h.mean())
            else:
                b=beaten(U2,V,off,rows); h=(b>=k); assert not (h&cert).any(); rec['cvx_random']=float(h.mean())
            lab[h]='f'
            if (lab=='?').any():
                if f=='all':
                    qs=np.unique(np.vstack([V[off[b]:off[b+1]] for i in np.flatnonzero(lab=='?') for b in np.flatnonzero(~M[i])]),axis=0)
                    if len(qs)>3000: qs=qs[rng.choice(len(qs),3000,False)]
                    U=[]
                    for q in qs:      # critical scale: 1/i on levels in [q_(i-1), q_i)
                        u=np.zeros(K); p=0
                        for i,l in enumerate(q,1): u[p:max(l,p)]=1/i; p=max(l,p)
                        U.append(u)
                else:
                    kn=np.unique(lv[L]); kn=np.append(kn[kn<1],1.); H=np.maximum(kn[:,None]-lv[None],0); H=H/H.max(1)[:,None].clip(1e-12)
                    U=list(H if len(H)<=600 else H[rng.choice(len(H),600,False)])
                    for _ in range(600): w=np.zeros(len(H)); j=rng.choice(len(H),min(len(H),rng.integers(2,6)),False); w[j]=rng.exponential(size=len(j)); U.append(w@H)
                b=beaten(U,V,off,rows); h=(b>=k)&(lab=='?'); assert not ((b>=k)&cert).any(); lab[h]='f'
            for i in np.flatnonzero(lab=='?'):
                a=rows[i]; PA=np.arange(off[a],off[a+1]); riv=[]
                for b in np.flatnonzero(~M[i]):
                    riv.append([q for q in range(off[b],off[b+1]) if not any((X[p]>=X[q]-TOL).all() for p in PA)])
                I=np.unique(np.r_[PA,[q for r in riv for q in r]]); pos_={p:j for j,p in enumerate(I)}; W_=W[I]
                if f=='all': kn=np.unique(np.r_[W_.ravel()]); kn=kn[kn<1]; F=(W_[:,:,None]<=kn).sum(1).astype(float)
                else: kn=np.unique(np.r_[W_.ravel(),1.]); kn=kn[kn>W_.min()]; F=np.maximum(kn-W_[:,:,None],0).sum(1)/(kn-W_.min())
                C['programmes']+=1; gap,w=programme(F,[pos_[p] for p in PA],[[pos_[q] for q in r] for r in riv]); win=0
                if w is not None:
                    c=F@w; ca=c[[pos_[p] for p in PA]].min(); win=sum(min(c[pos_[q]] for q in r)<ca-1e-9 for r in riv)
                lab[i]='f' if win>=k else 's' if gap is not None and gap<=1e-6 else '?'; C[f+lab[i]]+=1
            for c in 'cfs?': rec[f+'_'+c]=float((lab==c).mean())
        out.write(json.dumps(rec)+'\n')
    print(n,seed,mp,sh,dict(C),round(time.time()-t0),flush=True)
