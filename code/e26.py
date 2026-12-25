"""E26: query patterns with h >= 1. (2,2): two chains with the same two relations joined in the answer; five links: a chain of three joined with
a chain of two. Mixture certificates are checked in rational arithmetic."""
import sys,json,time
from fractions import Fraction as F
from fkg import *
n=sys.argv[1]; rng=np.random.default_rng(26); x=load(n)
if n=='ppi5k': x=pd.concat([x,x.rename(columns=dict(h='t',t='h'))]).groupby(['h','r','t'],as_index=False).w.max()
G=FKG(x);K=G.K;inc=collections.defaultdict(list);byr=collections.defaultdict(list)
for h,r,t in zip(x.h.values,x.r.values,x.t.values): inc[t].append((h,r)); byr[(t,r)].append(h)
pick=lambda L:L[rng.integers(len(L))]
def back(t,m):
    rs=[]
    for _ in range(m):
        if t not in inc: return None
        t,r=pick(inc[t]); rs.append(r)
    return t,rs[::-1]
def query(tp):
    t=x.t.values[rng.integers(len(x))]
    if tp=='22':
        a=back(t,2)
        if a is None or a[1][0]==a[1][1]and n!='junyi': return None
        L=byr.get((t,a[1][1])); m=pick(L); L=byr.get((m,a[1][0]))
        if not L: return None
        h=pick(L); return None if h==a[0] else [a,(h,a[1])]
    a,b=back(t,3),back(t,2)
    return None if a is None or b is None or a[0]==b[0] else [a,b]
def raw(q):
    B=[]
    for h,rs in q:
        cur={h:np.zeros((1,0),int)}
        for r in rs:
            nx=collections.defaultdict(list)
            for m,P in cur.items():
                e=G.out.get((m,r))
                if e is None: continue
                for t,l in zip(*e): nx[t].append(np.hstack([P,np.full((len(P),1),l)]))
            cur={t:np.unique(np.vstack(L),axis=0) for t,L in nx.items()}
            if sum(map(len,cur.values()))>30000: return None
        B.append(cur)
    T=set(B[0])&set(B[1])-{h for h,_ in q}; A={}
    if not 20<=len(T)<=400: return None
    for t in T:
        V,W=B[0][t],B[1][t]
        if len(V)*len(W)>3000: return None
        A[t]=np.hstack([np.repeat(V,len(W),0),np.tile(W,(len(V),1))])
    return A
def norm(A,sep):
    """columns of the (2,2) pattern: r1 r2 r1 r2"""
    O={}
    for t,V in A.items():
        V=np.hstack([np.sort(V[:,[0,2]],1),np.sort(V[:,[1,3]],1)+K]) if sep else np.sort(V,1)
        V=np.unique(V,axis=0); O[t]=V[pareto(V)] if len(V)>1 else V
    return O
def cnt(P,L): return (np.asarray(P)[:,None]<=np.asarray(L)[None]).sum(0)
def mixture(PA,Q,sep):
    """exact mixture certificate or None"""
    tops={K-1,2*K-1}; blocks=[(0,K),(K,2*K)] if sep else [(0,K)]; col=[]
    for lo,hi in blocks:
        L=[l for l in np.unique(np.r_[PA.ravel(),Q]) if lo<=l<hi-1]
        for l in L: col.append((lo,l))
    N=lambda p:[int(((p>=lo)&(p<=l)).sum()) for lo,l in col]
    M=np.array([N(p) for p in PA]);q=np.array(N(Q)); r=linprog(np.zeros(len(M)),A_ub=M.T,b_ub=q,A_eq=np.ones((1,len(M))),b_eq=[1],method='highs-ds')
    if r.status!=0: return None
    w=[F(z).limit_denominator(10000) for z in r.x]; assert sum(w)==1 and all(z>=0 for z in w)
    assert all(sum(a*int(b) for a,b in zip(w,M[:,j]))<=int(q[j]) for j in range(len(q))); return [str(z) for z in w if z]
out=[]; tm=float(sys.argv[2])
for tp in('22','5'):
    t0=time.time();got=tries=0
    while got<60 and time.time()-t0<tm:
        tries+=1;q=query(tp)
        if q is None: continue
        if any(len(G.out[(h,rs[0])][0])>60 for h,rs in q): continue
        A=raw(q)
        if A is None: continue
        got+=1
        for sep in((False,True) if tp=='22' and n!='junyi' else(False,)):
            ts,V,off=pack(norm(A,sep)); u0=np.r_[G.u0,G.u0] if sep else G.u0; s=cost(u0,V,off)
            rows=np.flatnonzero((s[None]<s[:,None]-1e-9).sum(1)<10)
            if len(rows)>60: continue
            U=scales(K,G.u0,None,200,rng)
            if sep: U2=scales(K,G.u0,None,200,rng); U=np.hstack([U,U2*np.exp(rng.normal(0,1.5,(200,1)))])
            S=np.array([cost(u,V,off) for u in U]); o=np.empty((len(rows),len(ts)),np.int64); big=u0*0
            certify(V,off,rows,big,big,True,S,o); st=dict(ds=n,tp=tp,sep=sep,n=len(ts),top=len(rows),pairs=len(rows)*(len(ts)-1),dom=int((o==1).sum()-len(rows)),lp=0,mix=0,w=[]); c0=((o!=1).sum(1)<10)
            for i,b in np.argwhere(o==2):
                a=rows[i];PA=V[off[a]:off[a+1]];ok=1;st['lp']+=1
                for z in range(off[b],off[b+1]):
                    if (PA>=V[z]).all(1).any(): continue
                    w=mixture(PA,V[z],sep)
                    if w is None: ok=0;break
                    st['w'].append(w)
                o[i,b]=ok if ok else 0; st['mix']+=ok
            st['cert']=float(((o!=1).sum(1)<10).mean()); st['cert_dom']=float(c0.mean()); out.append(st)
    print(n,tp,got,tries,round(time.time()-t0),flush=True)
json.dump(out,open(f'../results/e26_{n}.json','w'))
d=pd.DataFrame(out); print(d.groupby(['tp','sep'])[['n','top','pairs','dom','lp','mix','cert','cert_dom']].agg('mean').round(3).to_string()); print(d.groupby(['tp','sep'])[['pairs','dom','lp','mix']].sum())
