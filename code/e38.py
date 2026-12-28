"""E38 (Section 6.3, Tables 7, 8, S8a to S8d). Queries on the scores of a link predictor, where every entity is an answer and every intermediate entity gives a proof:
certified shares, seven named and 300 drawn t-norms, and the quality of the rankings under three t-norms. Replaces the labels of e36.py, with which it agrees (e38_check.py).

All proofs count, but few can matter for a list of ten. A proof is dropped if the proofs of ten other answers dominate it: whenever it beats a listed answer, under
any t-norm or in any comparison of single proofs, those ten beat the answer as well. The proofs that are left, a few thousand per query, decide everything.

Degrees: sigmoid   logistic function of the raw score
         platt     logistic function of a*score+b, fitted on the validation links against all other entities (one increasing map of the raw score as well)
         softmax   softmax over the tails
         qto       softmax times the number of known tails, at most 0.9999, and 1 for the training links (Bai et al., 2023, Eqs. 3 and 4)
usage: e38.py name model map queries [shape]    model=complex|transe; queries as in e36.py; writes ../results/e38_name_model_map[_shape].jsonl"""
import sys,os,json,time,ctypes,collections,numpy as np,numba as nb
from concurrent.futures import ThreadPoolExecutor
from e36 import front,key,under,esc,Predictor,draw,truth
NM=dict(p2='2p',p3='3p',i2='2i',pi='pi'); SD=.7
_g=np.random.default_rng(3); EXPO=np.array([np.exp(_g.normal(0,SD)) for _ in range(300)]); FAM=np.arange(300)%3       # the exponents of e29.py
# ---- t-norms by the logarithm of the generator, as a function of the cost c=-ln d
@nb.njit(cache=True)
def lgen(c,f):                                           # 0 -ln d, 1 (1-d)/d, 2 1-d, 3 (d^-2-1), 4 Frank with parameter 10
    if c<=0: return -np.inf
    if f==0: return np.log(c)
    if f==1: return np.log(np.expm1(c)) if c<30 else c
    if f==2: return np.log(-np.expm1(-c))
    if f==3: return np.log(np.expm1(2*c)) if c<30 else 2*c
    y=-np.expm1(-c)                                      # 1-d
    if y<.5: return np.log(-np.log1p(10*np.expm1(-np.log(10)*y)/9))
    if c<30: return np.log(np.log(9.)-np.log(np.expm1(np.log(10)*np.exp(-c))))
    return np.log(np.log(9.)-np.log(np.log(10.))+c)
@nb.njit(parallel=True,cache=True)
def value(V,own,n,f,p,cut):                              # log cost of the best proof of each of n answers; nilpotent t-norms are cut at degree 0
    m=V.shape[1]; s=np.empty(len(V))
    for i in nb.prange(len(V)):
        M=-np.inf; x=np.empty(m)
        for c in range(m): x[c]=p*lgen(V[i,c],f); M=max(M,x[c])
        if M==-np.inf or M==np.inf: s[i]=M; continue
        t=0.
        for c in range(m): t+=np.exp(x[c]-M)
        s[i]=M+np.log(t)
        if cut and s[i]>=0: s[i]=np.inf
    o=np.full(n,np.inf)
    for i in range(len(V)): o[own[i]]=min(o[own[i]],s[i])
    return o
NAMED=[('product',0,1.,0),('lukasiewicz',2,1.,1),('hamacher',1,1.,0),('yager2',2,2.,1),('schweizer',3,1.,0),('frank',4,1.,0)]
def stays(v,rows,k):                                     # fewer than k answers strictly better; v is a log cost
    o=np.sort(v); return np.searchsorted(o,np.where(np.isfinite(v[rows]),v[rows]-1e-6,v[rows]),'left')<k
# ---- which proofs can matter
POOL=ThreadPoolExecutor(nb.get_num_threads())
FAST=None                                                # logcost.c, if compiled: the same function as in degrees() below, faster
if os.path.exists(os.path.join(os.path.dirname(os.path.abspath(__file__)),'logcost.so')):
    os.environ['OMP_NUM_THREADS']=str(nb.get_num_threads()); FAST=ctypes.CDLL(os.path.join(os.path.dirname(os.path.abspath(__file__)),'logcost.so')).logcost
def degrees(S,soft):                                     # raw scores, columns are heads, into costs, in place; as in e36.py, in single precision
    if FAST and not soft and S.flags.c_contiguous: return FAST(S.ctypes.data_as(ctypes.c_void_p),ctypes.c_long(S.size))
    n=32 if soft else 2; B=[slice(i,i+n) for i in range(0,len(S),n)]
    if soft:
        M=np.max(list(POOL.map(lambda b:S[b].max(0),B)),0); z=(np.log(sum(POOL.map(lambda b:np.exp(S[b]-M).sum(0,dtype=float),B)))+M).astype(np.float32)
        def f(b): x=S[b]; np.subtract(z,x,out=x); np.maximum(x,0,out=x)
    else:
        def f(b):                                        # log(1+y), y=exp(-score); for y<=1 by the series of 2 artanh(y/(2+y)), which keeps small costs exact to seven digits
            x=S[b]; w=x<-30; y=np.exp(-np.maximum(x,-30)); u=y/(2+y); v=u*u; s=v/15+np.float32(1/13)
            for c in(11,9,7,5,3,1): s=s*v+np.float32(1/c)
            r=np.where(y<=1,2*u*s,np.log(1+y)); S[b]=np.where(w,-x,r)
    list(POOL.map(f,B))
@nb.njit(parallel=True,cache=True)
def keys(A,b,cvx):                                       # as in e36.py for prefixes that are already sorted, larger cost first
    m=A.shape[1]+1; o=np.empty((len(A),m))
    for i in nb.prange(len(A)):
        x=np.float64(b[i]); j=m-1
        while j>0 and A[i,j-1]<x: o[i,j]=A[i,j-1]; j-=1
        o[i,j]=x
        for c in range(j): o[i,c]=A[i,c]
        if cvx:
            s=0.
            for c in range(m): s+=-np.expm1(-o[i,c]); o[i,c]=s*(1-1e-12)
    return o
@nb.njit(cache=True)
def quick(X):                                            # drops rows dominated by the row with the least sum or the least maximum
    n,m=X.shape; w=np.ones(n,nb.boolean); a=0; b=0; sa=np.inf; sb=np.inf
    for i in range(n):
        s=X[i].sum()
        if s<sa: sa=s;a=i
        if X[i,0]<sb or (X[i,0]==sb and s<X[b].sum()): sb=X[i,0];b=i
    for i in range(n):
        for r in(a,b):
            if i==r: continue
            d=True
            for c in range(m):
                if X[r,c]>X[i,c]: d=False;break
            if d: w[i]=False
    w[a]=True; return X[w]
@nb.njit(cache=True)
def least(a,f):                                          # smallest last cost x with sorted(a,x) >= f in every place; a and f larger cost first
    m=len(f); b=np.inf
    for p in range(m):                                   # x in place p
        ok=True
        for c in range(p):
            if a[c]<f[c]: ok=False;break
        if ok:
            for c in range(p+1,m):
                if a[c-1]<f[c]: ok=False;break
        if ok: b=min(b,f[p])
    return b
@nb.njit(parallel=True,cache=True)
def bounds(A,F,off,k):                                   # for each prefix the cost of a last link from which on k of the reference answers dominate the proof
    o=np.empty(len(A)); G=len(off)-1
    for i in nb.prange(len(A)):
        w=np.empty(G)
        for g in range(G):
            b=np.inf
            for j in range(off[g],off[g+1]): b=min(b,least(A[i],F[j]))
            w[g]=b
        o[i]=np.partition(w,k-1)[k-1]
    return o
@nb.njit(parallel=True,cache=True)
def scan(A,mid,T,L):                                     # all proofs (prefix, last link) below the bounds
    n=L.shape[0]; N=L.shape[1]; M=np.zeros(N); c=np.zeros(n+1,np.int64)
    for i in range(len(A)): M[mid[i]]=max(M[mid[i]],T[i])
    s=np.zeros(N+1,np.int64)
    for j in mid: s[j+1]+=1
    s=np.cumsum(s); w=np.empty(len(A),np.int64); z=s[:-1].copy()
    for i in range(len(A)): w[z[mid[i]]]=i; z[mid[i]]+=1
    for t in nb.prange(n):
        l=L[t]; q=0
        for j in range(N):
            if l[j]<M[j]:
                for i in w[s[j]:s[j+1]]: q+=l[j]<T[i]
        c[t+1]=q
    c=np.cumsum(c); P=np.empty(c[-1],np.int64); O=np.empty(c[-1],np.int64)
    for t in nb.prange(n):
        l=L[t]; q=c[t]
        if c[t+1]==q: continue
        for j in range(N):
            if l[j]<M[j]:
                for i in w[s[j]:s[j+1]]:
                    if l[j]<T[i]: P[q]=i; O[q]=t; q+=1
    return P,O
@nb.njit(parallel=True,cache=True)
def many(V,F,off,k):                                     # proofs dominated by fewer than k of the reference answers
    o=np.empty(len(V),nb.boolean)
    for i in nb.prange(len(V)):
        c=0
        for g in range(len(off)-1):
            for j in range(off[g],off[g+1]):
                d=True
                for x in range(V.shape[1]):
                    if F[j,x]>V[i,x]: d=False;break
                if d: c+=1;break
            if c==k: break
        o[i]=c<k
    return o
@nb.njit(fastmath=True,cache=True)
def least32(l):
    v=np.float32(1e30)
    for i in range(len(l)): v=min(v,l[i])
    return v
@nb.njit(parallel=True,cache=True)
def extend(c,L,cap):                                     # as in e36.py with a larger limit on the number of pairs; c in single precision
    n=len(L); P=np.empty((n,cap,2)); K=np.zeros(n,np.int64); cm=c.min(); first=np.flatnonzero(c==cm); o=np.argsort(c); s_=c[o]
    for j in nb.prange(n):
        l=L[j]; lm=least32(l); lo=min(cm,lm); g=np.float32(1e30)      # g: least larger cost among the pairs with the least smaller cost
        if cm==lo:
            for i in first: g=min(g,max(cm,l[i]))
        if lm==lo:
            for i in range(n):
                if l[i]==lo: g=min(g,max(c[i],lo))
        m=np.searchsorted(s_,g,'right'); X=np.empty((m+1,2))
        a=np.float32(1e30); b=a                          # pairs with a larger cost above g are dominated, and so are those whose smaller cost is not below b,
        for e in range(m):                               # the smaller cost of the pair (a,b) with the least larger cost
            x=l[o[e]]; y=max(s_[e],x); z=min(s_[e],x)
            if y<a or (y==a and z<b): a=y; b=z
        X[0,0]=a; X[0,1]=b; u=1
        for e in range(m):
            x=l[o[e]]
            if x<=g and min(s_[e],x)<b: X[u,0]=max(s_[e],x); X[u,1]=min(s_[e],x); u+=1
        q=np.argsort(X[:u,0]); s=np.inf; m=0; i=0
        while i<u:
            z=X[q[i],0]; y=np.inf
            while i<u and X[q[i],0]==z: y=min(y,X[q[i],1]); i+=1
            if y<s:
                if m==cap: m=-1; break
                s=y; P[j,m,0]=z; P[j,m,1]=y; m+=1
        K[j]=m
    return P,K
@nb.njit(parallel=True,cache=True)
def best(A,mid,L,how):                                   # best proof of every answer: least sum of costs (0, product), largest cost (1, minimum), sum of 1-d (2, Lukasiewicz)
    n=len(L); N=L.shape[1]; o=np.empty(n); a=np.full(N,np.inf)
    for i in range(len(A)): a[mid[i]]=min(a[mid[i]],A[i].sum() if how==0 else A[i].max() if how==1 else (-np.expm1(-A[i])).sum())
    q=np.argsort(a); b=a[q]
    for t in nb.prange(n):                               # intermediate entities in the order of their prefix; no later one helps once the prefix alone costs more
        l=L[t]; v=np.inf
        for i in range(N):
            if b[i]>=v: break
            x=np.float64(l[q[i]]); v=min(v,b[i]+x if how==0 else max(b[i],x) if how==1 else b[i]-np.expm1(-x))
        o[t]=v
    return o
@nb.njit(parallel=True,cache=True)
def beaten(X,O,n,C,W,ix,cvx):
    """for each answer ix the largest number of answers strictly above it under one scale. A scale is a sum of up to m terms with weights W at the places C:
    steps (cost>=C, or cost>C if C<0 stands for an open end) for all scales, max(x-C,0) with x=1-d for convex generators. X holds costs, or 1-d"""
    S=len(C); out=np.zeros((S,len(ix)),np.int64)
    for s in nb.prange(S):
        b=np.full(n,np.inf)
        for i in range(len(X)):
            v=0.
            for c in range(X.shape[1]):
                x=X[i,c]
                for j in range(C.shape[1]):
                    if W[s,j]>0:
                        if cvx: v+=W[s,j]*max(x-C[s,j],0.)
                        elif x>abs(C[s,j]) or (C[s,j]>=0 and x==C[s,j]): v+=W[s,j]
            if v<b[O[i]]: b[O[i]]=v
        for g in range(len(ix)):
            a=b[ix[g]]; c=0
            for t in range(n): c+=b[t]<a-1e-7*a
            out[s,g]=c
    o=np.zeros(len(ix),np.int64)
    for g in range(len(ix)): o[g]=out[:,g].max()
    return o
def scales_for(l,V,F,esc,open_,rng,most=300):            # scales that may put many rivals above the open answers: from their own proofs and from those of their rivals
    I=np.unique(np.concatenate([np.flatnonzero(esc[l,g]) for g in open_])); I=I if len(I)<=most else rng.choice(I,most,False); m=V.shape[1]; Q=np.vstack([F[g][:20] for g in open_])
    if len(Q)>most: Q=Q[rng.choice(len(Q),most,False)]
    if l=='all':                                         # critical scales (Theorem 4), and steps of height 2, 1, 3 at the degrees of a proof (Proposition 1)
        h=1/np.arange(1,m+1); w=h-np.append(h[1:],0); A=-np.maximum(V[I],1e-300); H=np.array([2.,1,3])[:m]
        return np.vstack([A,Q]),np.vstack([np.tile(w,(len(A),1)),np.tile(H,(len(Q),1))])
    x=np.unique(np.r_[0.,-np.expm1(-np.vstack([V[I],Q])).ravel()]); x=x if len(x)<=most else np.append(rng.choice(x,most-1,False),0.); C=np.zeros((2*len(x)+most,3)); W=np.zeros_like(C)
    C[:len(x),0]=x; W[:len(x),0]=1; e=len(x); C[e:2*e,0]=x; W[e:2*e,0]=1; W[e:2*e,1]=rng.exponential(1,e)                 # one kink; one kink and the line 1-d
    C[2*e:]=rng.choice(x,(most,3)); W[2*e:]=rng.exponential(1,(most,3)); return C,W
class Model(Predictor):
    def __init__(s,name,model,cal):
        super().__init__(name,cal); s.model=model
        if model=='transe': z=np.load(f'../data/lp/{name}_transe.npz'); s.e,s.r=z['e'],z['r']; s.sq=(s.e*s.e).sum(1)
        z=np.load(f'../data/lp/{name}.npz'); s.train=collections.defaultdict(set); s.valid=z['valid']; s.tr=collections.defaultdict(list)
        for h,r,t in z['train']: s.train[h,r].add(t); s.tr[r].append((h,t))
        s.count=lambda H,r: np.array([max(len(s.train.get((h,r),())),1) for h in H])
        if cal=='platt': s.ab=s.fit()
    def raw(s,H,r):
        if s.model=='transe':
            Q=s.e[H]+s.r[r]; S=2*(s.e@Q.T); S-=s.sq[:,None]; S-=(Q*Q).sum(1)[None]; np.negative(S,out=S); np.maximum(S,1e-6,out=S); np.sqrt(S,out=S); np.negative(S,out=S); return np.ascontiguousarray(S)
        a,b=s.e[H,:s.d],s.e[H,s.d:]; c,z=s.r[r,:s.d],s.r[r,s.d:]; return np.ascontiguousarray(s.e@np.hstack([a*c-b*z,a*z+b*c]).T)
    def fit(s):                                          # logistic regression on validation links (h,r,t) against all entities that are no known tail, on 20,000 bins of the score
        by=collections.defaultdict(lambda:collections.defaultdict(list)); pos=[]; E=np.linspace(-60,60,20001); neg=np.zeros(20000)
        for h,r,t in s.valid: by[r][h].append(t)
        for r,D in by.items():
            H=np.array(sorted(D)); S=s.raw(H,r)
            for i,h in enumerate(H):
                v=S[:,i].astype(float); pos+=v[D[h]].tolist(); w=np.ones(s.N,bool); w[list(s.train.get((h,r),()))]=False; w[D[h]]=False; neg+=len(D[h])*np.histogram(np.clip(v[w],-59.9,59.9),E)[0]
        x=np.r_[np.array(pos),(E[1:]+E[:-1])/2]; y=np.r_[np.ones(len(pos)),np.zeros(20000)]; w=np.r_[np.ones(len(pos)),neg]; b=np.array([1.,-5.])
        for _ in range(100):
            p=1/(1+np.exp(-(b[0]*x+b[1]))); g=np.array([(w*(y-p)*x).sum(),(w*(y-p)).sum()]); h=w*p*(1-p); J=np.array([[(h*x*x).sum(),(h*x).sum()],[(h*x).sum(),h.sum()]]); st=np.linalg.solve(J,g); b+=st/max(1,np.abs(st).max()/2)
            if np.abs(st).max()<1e-9: break
        assert b[0]>0; return b
    def cost(s,H,r):
        S=s.raw(H,r)
        if s.cal=='platt': S*=np.float32(s.ab[0]); S+=np.float32(s.ab[1])
        degrees(S,s.cal in('softmax','qto'))
        if s.cal=='qto':
            S-=np.log(s.count(H,r)).astype(np.float32)[None]; np.maximum(S,np.float32(-np.log(1-1e-4)),out=S); ix={h:i for i,h in enumerate(H)}
            for h,t in s.tr[r]:
                if h in ix: S[t,ix[h]]=0
        return S
class Query:
    """prefixes A with their intermediate entity and the matrix L of last links (2p, 3p), or the list V of proofs with their answers (2i, pi)"""
    def __init__(s,P,q,tp):
        N=P.N; s.N=N; s.anc=sorted({h for h,_ in q}); s.al=np.delete(np.arange(N),s.anc); s.L=None
        if tp=='i2': s.V=np.stack([P.cost(np.array([h]),rs[0])[:,0] for h,rs in q],1).astype(float); s.own=np.arange(N)
        else:
            c=P.cost(np.array([q[0][0]]),q[0][1][0])[:,0]; L=P.matrix(q[0][1][1])
            if tp=='p2': s.A=c.astype(float)[:,None]; s.mid=np.arange(N); s.L=L
            else:
                Pf,K=extend(c,L,400); assert (K>0).all(),'front too long'; mid=np.repeat(np.arange(N),K); A=np.vstack([Pf[j,:K[j]] for j in range(N)])
                if tp=='p3': s.A,s.mid,s.L=A,mid,P.matrix(q[0][1][2])
                else: y=P.cost(np.array([q[1][0]]),q[1][1][0])[:,0].astype(float); s.V=np.hstack([A,y[mid][:,None]]); s.own=mid
        if s.L is None: s.V=-np.sort(-s.V,1); o=np.argsort(s.own,kind='stable'); s.V,s.own=s.V[o],s.own[o]; s.at=np.searchsorted(s.own,np.arange(N+1))
        def low(x): o=np.full(N,np.inf); np.minimum.at(o,s.own,x); return o
        s.s0,s.s1,s.s2=(best(s.A,s.mid,s.L,0),best(s.A,s.mid,s.L,1),best(s.A,s.mid,s.L,2)) if s.L is not None else (low(s.V.sum(1)),low(s.V[:,0]),low(-np.expm1(-s.V).sum(1)))
        for x in(s.s0,s.s1,s.s2): x[s.anc]=np.inf
    def proofs(s,a): return front(quick(keys(s.A,s.L[a][s.mid].astype(float),False) if s.L is not None else s.V[s.at[a]:s.at[a+1]]))
    def survivors(s,rows,k,extra=()):
        R=np.unique(np.r_[rows,np.argsort(s.s0)[:30],np.argsort(s.s1)[:30],np.array(extra,int)]); R=R[~np.isin(R,s.anc)]; F=[s.proofs(a) for a in R]; off=np.cumsum([0]+[len(f) for f in F]); FF=np.vstack(F); FO=np.repeat(R,[len(f) for f in F])
        if s.L is not None: T=bounds(s.A,FF,off,k); i,t=scan(s.A,s.mid,T,s.L); V=keys(s.A[i],s.L[t,s.mid[i]].astype(float),False); O=t
        else: w=many(s.V,FF,off,k); V,O=s.V[w],s.own[w]
        w=~np.isin(O,s.anc); V=np.vstack([FF,V[w]]); O=np.r_[FO,O[w]]; Z=np.unique(np.c_[O,V],axis=0); return Z[:,1:],Z[:,0].astype(int),R
def quality(Q,s,hard,every):                             # filtered reciprocal rank and hits at ten of the hard answers, ties at their mean rank
    o=np.ones(Q.N,bool); o[Q.anc]=False; o[list(every)]=False; b=np.sort(s[o]); v=s[hard]; lo=np.searchsorted(b,v*(1-1e-6),'left'); hi=np.searchsorted(b,v*(1+1e-6),'right'); r=1+(lo+hi)/2
    return [float((1/r).mean()),float((r<=10).mean())]
def reached(d,q):
    O=None
    for h,rs in q:
        c={h}
        for r in rs: c=set().union(*[d.get((x,r),()) for x in c])
        O=c if O is None else O&c
    return O
def label(P,q,tp,k=10,drawn=True,full=False):
    Q=Query(P,q,tp); s0=Q.s0; al=Q.al; srt=np.sort(s0[al]); eps=1e-6; rows=al[s0[al]<=srt[k-1]*(1+eps)+1e-12]; every=truth(P,q)-set(Q.anc); hard=sorted(every-reached(P.train,q))
    rec=dict(top=len(rows),answers=len(every),hard=len(hard),score=float(np.exp(-np.median(s0[rows]))))
    if hard: rec['quality']=[quality(Q,s0,hard,every),quality(Q,Q.s1,hard,every),quality(Q,np.where(Q.s2>=1,np.inf,Q.s2),hard,every)]
    rec['ones']=int((s0[al]<=1e-12).sum()); rec['zero']=int((Q.s2[al]<1).sum())     # answers of degree 1; answers of positive degree under Lukasiewicz
    if len(rows)>60: return rec
    rec.update(a=rows.tolist(),margin=((srt[k]-s0[rows])/max(srt[k],1e-12)).tolist(),true=[int(a in every) for a in rows],min=stays(np.log(np.maximum(Q.s1,1e-300)),rows,k).astype(int).tolist())
    V,O,R=Q.survivors(rows,k); rec['proofs']=len(V); own,O=np.unique(O,return_inverse=True); n=len(own); ix=np.searchsorted(own,rows); rec['cand']=n
    F=[Q.proofs(a) for a in rows]; rec['fronts']=[len(f) for f in F]; KV=keys(V[:,:-1],V[:,-1],True); esc_={}
    for cvx,l in((False,'all'),(True,'cvx')):
        ce=[];st=[]
        for g,a in enumerate(rows):
            f=front(keys(F[g][:,:-1],F[g][:,-1],cvx)); w=esc(f,KV if cvx else V); w&=O!=ix[g]; m=len(np.unique(O[w])); esc_[l,g]=w; nt=0
            for b in al[(abs(s0[al]-s0[a])<=eps*s0[a]+1e-12)&(al!=a)]:
                B=Q.proofs(b); h=front(keys(B[:,:-1],B[:,-1],cvx)); nt+=int(all(under(h,x*(1+1e-9)+1e-15) for x in f) and all(under(f,x*(1+1e-9)+1e-15) for x in h))
            ce.append(int(m<k)); st.append(int(m+nt<k))
        rec[l+'_cert']=ce; rec[l+'_strict']=st
    if drawn:
        N_=[stays(value(V,O,n,f,p,c),ix,k) for _,f,p,c in NAMED]+[np.array(rec['min'],bool)]; assert N_[0].all(); rec['named']=np.all(N_,0).astype(int).tolist()
        rec['named_uncut']=np.all([stays(value(V,O,n,f,p,0),ix,k) for _,f,p,c in NAMED]+[np.array(rec['min'],bool)],0).astype(int).tolist()
        z=np.array([stays(value(V,O,n,int(f),p,int(f)==2),ix,k) for f,p in zip(FAM,EXPO)]); rec['drawn']=np.round(z.mean(0),4).tolist()
        c=np.array(rec['all_cert'],bool); assert np.array(rec['named'],bool)[c].all() and z[:,c].all(),'a certified answer moved'
        c=np.array(rec['cvx_cert'],bool); assert z[(EXPO>=1)][:,c].all()
        rec['drawn_cvx']=np.round(z[EXPO>=1].mean(0),4).tolist(); rng=np.random.default_rng(38)
        for l,X,y in(('all',V,z),('cvx',-np.expm1(-V),z[EXPO>=1])):                          # answers without a certificate that fall under a scale that was tried
            c=np.array(rec[l+'_cert'],bool); f=~y.all(0); u=np.flatnonzero(~c&~f)
            if len(u): C,W=scales_for(l,V,F,esc_,u,rng); f|=beaten(X,O,n,C,W,ix,l=='cvx')>=k; assert not (f&c).any(),(l,'a certified answer falls')
            rec[l+'_fall']=f.astype(int).tolist()
    return (rec,Q,V,O,rows,ix,esc_,F) if full else rec
def queries(P,NQ,tp,seed=36):                            # the queries of e36.py; more of them continue the same sequence
    rng=np.random.default_rng([seed,len(tp),ord(tp[0])]); Q=[]
    while len(Q)<NQ:
        q=draw(P,tp,rng)
        if q and q not in Q: Q.append(q)
    return sorted(Q,key=lambda q:q[0][1])
def prepare(P):
    P.F=P.full; P.start=collections.defaultdict(list); P.into=collections.defaultdict(list)
    for (h,r),ts in sorted(P.full.items()):
        P.start[h].append(r)
        for t in sorted(ts): P.into[t].append((h,r))
    return P
if __name__=='__main__':
    name,model,cal,NQ=sys.argv[1:4]+[int(sys.argv[4])]; only=sys.argv[5:]; t0=time.time(); P=prepare(Model(name,model,cal)); print(name,model,cal,getattr(P,'ab',''),flush=True)
    for tp in only or('i2','p2','pi','p3'):
        out=open(f'../results/e38_{name}_{model}_{cal}_{NM[tp]}.jsonl','w'); P.memo.clear()
        for q in queries(P,NQ,tp):
            t1=time.time(); r=label(P,q,tp); out.write(json.dumps(dict(ds=name,model=model,cal=cal,tp=NM[tp],q=str(q),**r,sec=round(time.time()-t1,2)))+'\n'); out.flush()
        print(name,model,cal,tp,round(time.time()-t0),flush=True)
