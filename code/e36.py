"""E36 (Section 6.3, Tables 7 and S8). Certified shares when the degrees are the scores of a link predictor (lp_train.py), so that every entity is an answer and every
intermediate entity gives a proof. No candidate is dropped by a beam: all proofs are compared.
A query is a chain or intersection in the full graph whose first link is a test link. Two ways to turn scores into degrees:
  sigmoid   1/(1+exp(-score)); all links on one increasing map of the raw score
  softmax   softmax over the tails, so that the degrees of the links (h,r,.) sum to 1
Degrees are kept as costs -log d in single precision, which resolves degrees close to 1.
usage: e36.py name queries [seed]     appends to ../results/e36_name.jsonl, one line per query and calibration"""
import sys,os,json,time,collections,numpy as np,numba as nb
@nb.njit(cache=True)
def front(X):                                            # rows not dominated by another row; smaller is better
    o=np.argsort(X.sum(1)); X=X[o]; keep=[]
    for i in range(len(X)):
        ok=True
        for j in keep:
            d=True
            for c in range(X.shape[1]):
                if X[j,c]>X[i,c]: d=False;break
            if d: ok=False;break
        if ok: keep.append(i)
    return X[np.array(keep)]
@nb.njit(cache=True)
def key(p,cvx):                                          # costs of one proof, largest first; for convex generators partial sums of 1-d
    q=np.sort(p)[::-1]
    if cvx:
        s=0.
        for c in range(len(q)): s+=-np.expm1(-q[c]); q[c]=s*(1-1e-12)
    return q
@nb.njit(cache=True)
def under(F,q):
    for i in range(len(F)):
        d=True
        for c in range(len(q)):
            if F[i,c]>q[c]: d=False;break
        if d: return True
    return False
@nb.njit(parallel=True,cache=True)
def keys(A,b,cvx):                                       # A: prefixes (n,m-1), b: cost of the last link (n)
    o=np.empty((len(A),A.shape[1]+1))
    for i in nb.prange(len(A)):
        p=np.empty(A.shape[1]+1); p[:-1]=A[i]; p[-1]=b[i]; o[i]=key(p,cvx)
    return o
@nb.njit(cache=True)
def f32(b): return np.array([b],np.int32).view(np.float32)[0]
@nb.njit(parallel=True,cache=True)
def limits(F,A,mid,n,cvx):
    """For every intermediate entity the largest cost of the last link with which some proof through it still escapes all proofs F, as an exclusive bound:
    a rival escapes if and only if one of its last links costs less. For a fixed prefix the escaping costs form an interval from 0, whose end is found by
    bisection over the single precision numbers, so nothing is rounded."""
    m=A.shape[1]+1; T=np.zeros(n,np.int32); s=np.zeros(n+1,np.int64)
    for j in mid: s[j+1]+=1
    s=np.cumsum(s); w=np.empty(len(A),np.int64); c=s[:-1].copy()        # rows of A grouped by intermediate entity
    for i in range(len(A)): w[c[mid[i]]]=i; c[mid[i]]+=1
    for j in nb.prange(n):
        p=np.empty(m); t=np.int32(0)
        for i in w[s[j]:s[j+1]]:
            if t==0x7f7fffff: break                                     # a proof through j escapes whatever the last link costs
            p[:-1]=A[i]; p[-1]=np.float64(f32(t))
            if under(F,key(p,cvx)): continue                            # no larger limit than those before
            lo=np.int32(t+1); hi=np.int32(0x7f7fffff)                   # smallest number that does not escape
            while lo<hi:
                x=np.int32((np.int64(lo)+np.int64(hi))//2); p[-1]=np.float64(f32(x))
                if under(F,key(p,cvx)): hi=x
                else: lo=np.int32(x+1)
            t=lo
        T[j]=t
    o=np.empty(n,np.float32)
    for j in range(n): o[j]=f32(T[j])
    return o
@nb.njit(parallel=True,cache=True)
def rivals(T,own,L,todo,k):                              # for each row of T, the limits of answer own[g], the number of answers in todo with a last link below it, counted up to k
    n=np.zeros(len(T),np.int64); N=L.shape[1]            # L[t] holds the last links into t
    for s in range(0,len(todo),256):
        G=np.flatnonzero(n<k); w=np.zeros((256,len(T)),np.int64)
        if len(G)==0: break
        for j in nb.prange(min(256,len(todo)-s)):
            t=todo[s+j]; l=L[t]
            for u in range(0,N,1024):
                left=0
                for g in G:
                    if w[j,g] or own[g]==t: continue
                    c=0; x=T[g]
                    for i in range(u,min(u+1024,N)): c+=l[i]<x[i]
                    if c: w[j,g]=1
                    else: left+=1
                if left==0: break
        for g in G: n[g]+=w[:,g].sum()
    return np.minimum(n,k)
@nb.njit(parallel=True,cache=True)
def degrees(S,soft):                                     # raw scores, columns are heads, into costs, in place
    n,m=S.shape; z=np.zeros(m); M=np.full(m,-np.inf)
    if soft:
        for b in nb.prange(16):
            for h in range(b*m//16,(b+1)*m//16):
                for t in range(n): M[h]=max(M[h],S[t,h])
                for t in range(n): z[h]+=np.exp(S[t,h]-M[h])
        z=np.log(z)
    for t in nb.prange(n):
        for h in range(m):
            x=np.float64(S[t,h])
            S[t,h]=max(z[h]+M[h]-x,0.) if soft else np.log1p(np.exp(-x)) if x>-30 else -x
@nb.njit(parallel=True,cache=True)
def best(A,mid,L,how):                                   # cost of the best proof of every answer: how=0 sum (product), 1 maximum (minimum t-norm)
    n=len(L); N=L.shape[1]; o=np.empty(n); a=np.full(N,np.inf)
    for i in range(len(A)): a[mid[i]]=min(a[mid[i]],A[i].sum() if how==0 else A[i].max())
    for t in nb.prange(n):
        l=L[t]; v=np.inf
        if how==0:
            for i in range(N): v=min(v,a[i]+l[i])
        else:
            for i in range(N): v=min(v,max(a[i],np.float64(l[i])))
        o[t]=v
    return o
@nb.njit(parallel=True,cache=True)
def extend(c,L):                                         # prefixes of two links: undominated pairs (c[m1],L[m2,m1]) for each m2, larger cost first
    n=len(L); P=np.empty((n,64,2)); K=np.zeros(n,np.int64); o=np.argsort(c)
    for j in nb.prange(n):
        # a pair is kept if no other has a smaller or equal larger cost and a smaller or equal smaller cost
        best=np.inf; X=np.empty((n,2)); u=0; l=L[j]
        for i in range(n): best=min(best,max(c[i],np.float64(l[i])))
        lo=np.inf
        for i in o: lo=min(lo,min(c[i],np.float64(l[i])))
        # pairs whose larger cost exceeds that of the pair with the smallest smaller cost are dominated
        cap=np.inf
        for i in range(n):
            a,b=c[i],np.float64(l[i])
            if min(a,b)==lo: cap=min(cap,max(a,b))
        for i in range(n):
            a,b=c[i],np.float64(l[i])
            if max(a,b)<=cap: X[u,0]=max(a,b); X[u,1]=min(a,b); u+=1
        q=np.argsort(X[:u,0]); s=np.inf; m=0; i=0
        while i<u:
            z=X[q[i],0]; y=np.inf
            while i<u and X[q[i],0]==z: y=min(y,X[q[i],1]); i+=1
            if y<s:
                s=y; P[j,m,0]=z; P[j,m,1]=y; m+=1
                if m==64: K[j]=-1; break
        if K[j]>=0: K[j]=m
    return P,K
class Predictor:
    def __init__(s,name,cal):
        z=np.load(f'../data/lp/{name}.npz'); s.e,s.r=z['e'],z['r']; s.N=len(s.e); s.d=s.e.shape[1]//2; s.cal=cal; s.memo={}
        s.full=collections.defaultdict(set)
        for q in('train','valid','test'):
            for h,r,t in z[q]: s.full[h,r].add(t)
        s.test=z['test']
    def cost(s,H,r):                                     # costs of the links (h,r,t), one row for each t, one column for each h in H
        a,b=s.e[H,:s.d],s.e[H,s.d:]; c,z=s.r[r,:s.d],s.r[r,s.d:]; S=np.ascontiguousarray(s.e@np.hstack([a*c-b*z,a*z+b*c]).T); degrees(S,s.cal=='softmax'); return S
    def matrix(s,r):
        if r not in s.memo:
            if len(s.memo)>=3: s.memo.pop(next(iter(s.memo)))
            s.memo[r]=s.cost(np.arange(s.N),r)
        return s.memo[r]
def truth(P,q):                                          # answers in the full graph
    O=None
    for h,rs in q:
        c={h}
        for r in rs: c=set().union(*[P.full.get((x,r),()) for x in c])
        O=c if O is None else O&c
    return O
def draw(P,tp,rng):
    F=P.F; h,r,t=P.test[rng.integers(len(P.test))]; q=[(h,[r])]
    for _ in range(dict(p2=1,p3=2,i2=0,pi=1)[tp]):
        rs=P.start.get(t)
        if not rs: return None
        r=rs[rng.integers(len(rs))]; z=sorted(F[t,r]); t=z[rng.integers(len(z))]; q[0][1].append(r)
    if tp in('i2','pi'):
        c=[x for x in P.into[t] if x!=(h,r) ] if tp=='i2' else P.into[t]
        c=[x for x in c if x[0]!=h]
        if not c: return None
        b=c[rng.integers(len(c))]; q.append((b[0],[b[1]]))
    return [(int(h),[int(x) for x in rs]) for h,rs in q]
def label(P,q,tp,k=10):
    N=P.N; one=np.zeros(1,np.int64); anc=[h for h,_ in q]
    if tp=='i2': A=None; X=np.stack([P.cost(np.array([h]),rs[0])[:,0] for h,rs in q],1).astype(float)
    else:
        c=P.cost(np.array([q[0][0]]),q[0][1][0])[:,0].astype(float); L=P.matrix(q[0][1][1])
        if tp=='p2': A=c[:,None]; mid=np.arange(N)
        else:
            Pf,K=extend(c,L); assert (K>0).all(),'front too long'; mid=np.repeat(np.arange(N),K); A=np.vstack([Pf[j,:K[j]] for j in range(N)])
            if tp=='p3': L=P.matrix(q[0][1][2])
            else: y=P.cost(np.array([q[1][0]]),q[1][1][0])[:,0].astype(float)
    if tp in('p2','p3'): o=np.argsort(A.sum(1),kind='stable'); A=A[o]; mid=mid[o]; s0=best(A,mid,L,0); s1=best(A,mid,L,1)
    else:                                                # one or few proofs per answer: list them
        if tp=='i2': V=X; own=np.arange(N)
        else: V=np.hstack([A,y[mid][:,None]]); own=mid
        s0=np.full(N,np.inf); np.minimum.at(s0,own,V.sum(1)); s1=np.full(N,np.inf); np.minimum.at(s1,own,V.max(1))
    s0[anc]=np.inf; s1[anc]=np.inf; al=np.delete(np.arange(N),sorted(set(anc))); srt=np.sort(s0[al]); eps=1e-6
    rows=al[s0[al]<=srt[k-1]*(1+eps)+1e-12]; rec=dict(top=len(rows),a=rows.tolist(),margin=((srt[k]-s0[rows])/max(srt[k],1e-12)).tolist(),godel=[int((s1[al]<s1[a]*(1-eps)).sum()<k) for a in rows])
    if len(rows)>60: return None
    T=truth(P,q); rec['true']=[int(a in T) for a in rows]; o=al[np.argsort(s0[al],kind='stable')]
    for cvx,l in((False,'all'),(True,'cvx')):
        ce=[];st=[]
        if tp in('p2','p3'): cnt=rivals(np.array([limits(front(keys(A,L[a][mid].astype(float),cvx)),A,mid,N,cvx) for a in rows]),rows,L,o,k)
        if tp not in('p2','p3'): KV=keys(V[:,:-1],V[:,-1],cvx)
        for g,a in enumerate(rows):
            if tp in('p2','p3'):
                F=front(keys(A,L[a][mid].astype(float),cvx)); n=int(cnt[g])
            else: F=front(KV[own==a]); w=esc(F,KV); n=len(set(own[w].tolist())-set(anc)-{int(a)})
            tie=al[(abs(s0[al]-s0[a])<=eps*s0[a]+1e-12)&(al!=a)]; nt=0
            for b in tie:                                # tied under every scale: each answer is certified against the other
                G=front(keys(A,L[b][mid].astype(float),cvx)) if tp in('p2','p3') else front(KV[own==b])
                nt+=int(all(under(G,x*(1+1e-9)+1e-15) for x in F) and all(under(F,x*(1+1e-9)+1e-15) for x in G))
            ce.append(int(n<k)); st.append(int(n+nt<k))
        rec[l+'_cert']=ce; rec[l+'_strict']=st
    return rec
@nb.njit(parallel=True,cache=True)
def esc(F,U):
    o=np.empty(len(U),nb.boolean)
    for i in nb.prange(len(U)): o[i]=not under(F,U[i])
    return o
if __name__=='__main__':
    name,NQ=sys.argv[1],int(sys.argv[2]); seed=int(sys.argv[3]) if len(sys.argv)>3 else 36; NM=dict(p2='2p',p3='3p',i2='2i',pi='pi'); t0=time.time()
    Ps=[Predictor(name,c) for c in('sigmoid','softmax')]; P=Ps[0]; P.F=P.full; P.start=collections.defaultdict(list); P.into=collections.defaultdict(list)
    for (h,r),ts in sorted(P.full.items()):
        P.start[h].append(r)
        for t in sorted(ts): P.into[t].append((h,r))
    fn=f'../results/e36_{name}.jsonl'; done=set()        # an interrupted run is continued
    if os.path.exists(fn): done={(x['cal'],x['tp'],x['q']) for x in map(json.loads,open(fn))}
    out=open(fn,'a')
    for tp in('i2','p2','pi','p3'):
        rng=np.random.default_rng([seed,len(tp),ord(tp[0])]); Q=[]; dr=0
        while len(Q)<NQ:
            dr+=1; q=draw(P,tp,rng)
            if q and q not in Q: Q.append(q)
        Q.sort(key=lambda q:q[0][1])                     # equal relations together, so that their matrices are reused
        for p in Ps:
            p.memo.clear(); lost=0
            for q in Q:
                if (p.cal,NM[tp],str(q)) in done: continue
                t1=time.time(); r=label(p,q,tp)
                if r is None: lost+=1; continue
                out.write(json.dumps(dict(ds=name,cal=p.cal,tp=NM[tp],q=str(q),**r,sec=round(time.time()-t1,2)))+'\n'); out.flush()
            p.memo.clear(); print(name,tp,p.cal,'draws',dr,'more than 60 tied',lost,round(time.time()-t0),flush=True)
