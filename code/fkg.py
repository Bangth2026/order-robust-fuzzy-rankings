"""Core: fuzzy KG, proofs, order-robust certification.
u = -log phi(level) >= 0, non-increasing in level.  A proof is a sorted level vector (worst first), padded with TOP."""
import numpy as np,pandas as pd,glob,numba as nb,collections
from scipy.optimize import linprog
D='../data/'
DIGITS=dict(nl27k=12)      # decimals that are kept; six for the other graphs, where this merges no degrees
def tol(n): return 1e-13 if n=='nl27k' else 1e-9      # costs and sums of degrees closer than this are equal; below the smallest distance of two degrees
def load(n):
    if n in('cn15k','nl27k','ppi5k'):
        x=pd.read_csv(D+f'ukge/data/{n}/data.tsv',sep='\t',header=None,names=['h','r','t','w'])
        # the released file of NL27k holds degrees from 0.9 to 1; [0.9,1] -> [0.1,1] gives the scale of Chen et al. (2019), with their mean 0.797 and standard deviation 0.242
        if n=='nl27k': assert x.w.min()>=.9; x['w']=1-9*(1-x.w)
    elif n=='onet20k':
        x=pd.concat([pd.read_csv(D+f'onet/{s}.tsv',sep='\t',header=None,names=['h','r','t','w']) for s in('train','val','test')])
    elif n=='junyi':
        y=pd.concat([pd.read_csv(D+'jy/relationship_annotation_%s.csv'%s) for s in('training','testing')])
        ids={e:i for i,e in enumerate(sorted(set(y.Exercise_A)|set(y.Exercise_B)))}
        x=pd.DataFrame(dict(h=y.Exercise_A.map(ids),r=0,t=y.Exercise_B.map(ids),w=((y.Prerequisite_avg)/9).round(6)))
    x=x[(x.w>0)&(x.h!=x.t)].groupby(['h','r','t'],as_index=False).w.max()
    x['w']=x.w.clip(upper=1).round(DIGITS.get(n,6))
    return x
class FKG:
    def __init__(s,x,sym=False):
        if sym: x=pd.concat([x,x.rename(columns=dict(h='t',t='h'))]).groupby(['h','r','t'],as_index=False).w.max()
        s.x=x; s.lv=np.unique(np.append(x.w.values,1.0)); s.K=len(s.lv)      # last level is 1.0 (=TOP)
        x=x.assign(l=np.searchsorted(s.lv,x.w.values))
        s.out={}
        for (h,r),g in x.groupby(['h','r']): s.out[(h,r)]=(g.t.values,g.l.values)
        s.u0=-np.log(s.lv)
@nb.njit(cache=True)
def pareto(V):
    """keep vectors not (weakly) dominated: V sorted ascending per row, larger is better"""
    n,m=V.shape; keep=np.ones(n,nb.boolean)
    for i in range(n):
        for j in range(n):
            if i!=j and keep[j]:
                ge=True;eq=True
                for c in range(m):
                    if V[j,c]<V[i,c]: ge=False;break
                    if V[j,c]>V[i,c]: eq=False
                if ge and (not eq or j<i): keep[i]=False;break
    return keep
def reach(G,h,rels):
    """label-correcting over the relation chain; returns {t: Pareto matrix (n, len(rels))}"""
    cur={h:np.zeros((1,0),int)}
    for r in rels:
        nxt=collections.defaultdict(list)
        for m,P in cur.items():
            e=G.out.get((m,r))
            if e is None: continue
            for t,l in zip(*e):
                nxt[t].append(np.hstack([P,np.full((len(P),1),l)]))
        cur={}
        for t,L in nxt.items():
            V=np.unique(np.sort(np.vstack(L),1),axis=0)
            cur[t]=V[pareto(V)] if len(V)>1 else V
    return cur
def answers(G,q):
    """q: list of (anchor, rel chain) branches joined on the answer variable"""
    B=[reach(G,h,r) for h,r in q]
    T=set.intersection(*[set(b) for b in B])-{h for h,_ in q}
    A={}
    for t in T:
        V=B[0][t]
        for b in B[1:]:
            W=b[t]; V=np.hstack([np.repeat(V,len(W),0),np.tile(W,(len(V),1))])
        V=np.unique(np.sort(V,1),axis=0)
        A[t]=V[pareto(V)] if len(V)>1 else V
    return A
def pack(A):
    ts=sorted(A); off=np.cumsum([0]+[len(A[t]) for t in ts]); return ts,np.vstack([A[t] for t in ts]).astype(np.int64),off
def cost(u,V,off): return np.minimum.reduceat(u[V].sum(1),off[:-1])
@nb.njit(cache=True)
def dom(P,Q):
    for c in range(len(P)):
        if P[c]<Q[c]: return False
    return True
@nb.njit(cache=True)
def maxgap(P,Q,lo,hi):
    """max over non-increasing u in [lo,hi] of u.P - u.Q (cost of P minus cost of Q). exact DP on the chain:
    each block takes one value, which can be chosen among the box bounds of the levels involved."""
    m=len(P); L=np.empty(2*m,nb.int64); C=np.empty(2*m); n=0
    i=j=0
    while i<m or j<m:                      # merge ascending levels
        l=min(P[i] if i<m else 1<<60, Q[j] if j<m else 1<<60); c=0.
        while i<m and P[i]==l: c+=1;i+=1
        while j<m and Q[j]==l: c-=1;j+=1
        if c!=0: L[n]=l;C[n]=c;n+=1
    if n==0: return 0.
    cand=np.empty(2*n)
    for k in range(n): cand[2*k]=lo[L[k]];cand[2*k+1]=hi[L[k]]
    cand.sort(); nc=2*n
    f=np.zeros(nc)                          # f[v]=best for levels k.. with u_k<=cand[v]; go from best level to worst
    g=np.empty(nc)
    for k in range(n-1,-1,-1):              # level n-1 has the smallest u; build g(v)=best using u_k==cand v
        for v in range(nc):
            ok=lo[L[k]]-1e-15<=cand[v]<=hi[L[k]]+1e-15
            g[v]=C[k]*cand[v]+f[v] if ok else -np.inf
        b=-np.inf
        for v in range(nc):
            if g[v]>b:b=g[v]
            f[v]=b
    return f[nc-1]
@nb.njit(cache=True)
def certify(V,off,rows,lo,hi,ordinal,S,out):
    """out[i,b]: 1 certified (a never strictly worse than b), 0 refuted by a sampled scale, 2 undecided"""
    n=len(off)-1
    for ii in range(len(rows)):
        a=rows[ii]
        for b in range(n):
            if a==b: out[ii,b]=1;continue
            ref=False
            for s in range(S.shape[0]):
                if S[s,a]>S[s,b]+1e-9: ref=True;break
            if ref: out[ii,b]=0;continue
            allq=True
            for q in range(off[b],off[b+1]):
                ok=False
                for p in range(off[a],off[a+1]):
                    if ordinal: ok=dom(V[p],V[q])
                    else: ok=maxgap(V[p],V[q],lo,hi)<=1e-12
                    if ok:break
                if not ok: allq=False;break
            out[ii,b]=1 if allq else 2
def lp(PA,Q,lo=None,hi=None):
    """max_u min_P (u.P - u.Q); >0 means some scale makes a strictly worse. ordinal: normalised u<=1"""
    L=np.unique(np.concatenate([PA.ravel(),Q])); n=len(L); ix={l:i for i,l in enumerate(L)}
    def vec(p):
        v=np.zeros(n)
        for l in p: v[ix[l]]+=1
        return v
    A=[np.append(vec(Q)-vec(p),1.) for p in PA]
    for i in range(n-1):
        r=np.zeros(n+1); r[i+1]=1;r[i]=-1;A.append(r)
    bd=[(0,1) if lo is None else (lo[l],hi[l]) for l in L]+[(None,None)]
    c=np.zeros(n+1);c[-1]=-1
    r=linprog(c,A_ub=np.array(A),b_ub=np.zeros(len(A)),bounds=bd,method='highs')
    return -r.fun
def scales(K,u0,rho,n,rng):
    """sample non-increasing scales (over sorted levels); last level (1.0) has u=0. rho=None -> ordinal"""
    out=[]
    for i in range(n):
        if rho is None:
            m=i%4
            if m==0: d=rng.exponential(size=K-1)
            elif m==1: d=rng.exponential(size=K-1)*(rng.random(K-1)<min(1,5/K))
            elif m==2: d=np.exp(rng.normal(0,3,K-1))
            else: d=np.exp(np.linspace(0,rng.normal(0,12),K-1))*rng.exponential(size=K-1)
            if d.sum()==0: d[rng.integers(K-1)]=1
            u=np.append(np.cumsum(d[::-1])[::-1],0); out.append(u/u.max())
        else:
            lo,hi=u0/rho,u0*rho; m=i%3
            if m==0: v=np.where(np.arange(K)<=rng.integers(K),hi,lo)
            elif m==1:
                z=np.interp(np.arange(K),np.sort(rng.choice(K,min(K,8),False)),rng.uniform(-1,1,min(K,8))); v=u0*rho**z
            else:
                a=rng.uniform(-1,1); v=u0*rho**np.full(K,a); j=np.sort(rng.integers(0,K,2)); v[j[0]:j[1]]=(lo if rng.random()<.5 else hi)[j[0]:j[1]]
            v=np.maximum.accumulate(v[::-1])[::-1]
            out.append(np.clip(v,lo,hi))
    return np.array(out)
def cert_query(G,A,k,rho,U,rows=None):
    """returns dict with sound certain/possible flags for the answers in rows (default all)"""
    ts,V,off=pack(A); n=len(ts); rows=np.arange(n) if rows is None else np.asarray(rows)
    S=np.array([cost(u,V,off) for u in U])
    lo,hi=(G.u0,G.u0) if rho is None else (G.u0/rho,G.u0*rho)
    out=np.empty((len(rows),n),np.int64); certify(V,off,rows,lo,hi,rho is None,S,out)
    nlp=0;mix=0
    for i,b in np.argwhere(out==2):
        a=rows[i];PA=V[off[a]:off[a+1]];ok=1;nlp+=1
        for q in range(off[b],off[b+1]):
            if lp(PA,V[q],None if rho is None else lo,None if rho is None else hi)>1e-9: ok=0;break
        out[i,b]=ok; mix+=ok
    return ts,V,off,S,out,nlp,mix
