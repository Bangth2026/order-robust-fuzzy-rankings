"""E43 (Section 6.3, Table S8i). The published test queries of Ren and Leskovec (2020) for NELL995, a graph with 63,361 entities. The labels are those of e38.py. The matrix
of all links of one relation has four billion entries there and does not fit into memory, so it is computed in blocks of tails, and heads are skipped only where a bound shows that they cannot matter.
usage: e43.py bench folder map shape queries [model]     folder is made by prep_nell.py; writes ../results/e43_nell995_model_map_shape.jsonl
       e43.py check name map shape queries               compares with the labels of e38.py on a small graph"""
import sys; from e42 import *
import e38
@nb.njit(parallel=True,cache=True)
def better(a,Z,V,act):                                   # improves the least sum of costs and the least largest cost of the tails act by the heads with first costs a.
    for t in nb.prange(len(act)):                        # Z holds scores z, whose cost log(1+exp(-z)) is above -z, so most of them need no logarithm
        l=Z[t]; j=act[t]; u,v=V[0,j],V[1,j]
        for i in range(len(a)):
            y=-np.float64(l[i])
            if y<u-a[i] or y<v:
                x=np.log1p(np.exp(y)) if y<30 else y; u=min(u,a[i]+x); v=min(v,max(a[i],x))
        V[0,j]=u; V[1,j]=v
@nb.njit(parallel=True,cache=True)
def above(Z,z):                                          # places of the scores above the threshold of their head
    n=len(Z); c=np.zeros(n+1,np.int64)
    for t in nb.prange(n):
        l=Z[t]; q=0
        for j in range(len(z)): q+=l[j]>z[j]
        c[t+1]=q
    c=np.cumsum(c); I=np.empty(c[-1],np.int64); T=np.empty(c[-1],np.int64)
    for t in nb.prange(n):
        l=Z[t]; q=c[t]
        if c[t+1]>q:
            for j in range(len(z)):
                if l[j]>z[j]: I[q]=j; T[q]=t; q+=1
    return I,T
class Blocks(Query):                                     # Query of e38.py without the matrix of last links
    def __init__(s,P,q,tp,size=2000):
        s.chain=False
        if tp=='i2': super().__init__(P,q,tp); return
        assert tp in('p2','pi') and P.cal in('sigmoid','platt'); N=P.N; s.N=N; s.P=P; s.size=size; s.anc=sorted({h for h,_ in q}); s.al=np.delete(np.arange(N),s.anc); s.memo={}; s.rows={}; s.L=None
        c=P.cost(np.array([q[0][0]]),q[0][1][0])[:,0]; r=q[0][1][1]; z=P.r[r]; e=P.e; d=P.d
        s.H=e+z if P.model=='transe' else np.hstack([e[:,:d]*z[:d]-e[:,d:]*z[d:],e[:,:d]*z[d:]+e[:,d:]*z[:d]]); s.hq=(s.H*s.H).sum(1); B=[slice(i,min(i+size,N)) for i in range(0,N,size)]; s.B=B
        if tp=='p2':
            s.A=c.astype(float)[:,None]; s.mid=np.arange(N)
            a=s.A[:,0]; j=np.argsort(a,kind='stable'); lo=np.minimum.accumulate(s.least()[j][::-1])[::-1]
            s.s0,s.s1,s.s2=np.hstack([s.first(np.arange(b.start,b.stop),a[j],j,lo) for b in B]); s.chain=True
        else:
            V=[];own=[]; y=P.cost(np.array([q[1][0]]),q[1][1][0])[:,0].astype(float); s.chain=False
            for b in B:
                Pf,K=extend(c,s.links(b),400); assert (K>0).all(),'front too long'; mid=np.repeat(np.arange(b.start,b.stop),K); V.append(np.hstack([np.vstack([Pf[j,:K[j]] for j in range(len(K))]),y[mid][:,None]])); own.append(mid)
            s.V=-np.sort(-np.vstack(V),1); s.own=np.concatenate(own); s.at=np.searchsorted(s.own,np.arange(N+1))
            def low(x): o=np.full(N,np.inf); np.minimum.at(o,s.own,x); return o
            s.s0,s.s1,s.s2=low(s.V.sum(1)),low(s.V[:,0]),low(-np.expm1(-s.V).sum(1))
        for x in(s.s0,s.s1,s.s2): x[s.anc]=np.inf
    def least(s):                                        # lower bound of the cost of the last link from every head, by the inequality of Cauchy and Schwarz
        P=s.P; x=np.zeros(s.N) if P.model=='transe' else np.sqrt(s.hq.astype(float))*np.sqrt((P.e.astype(float)**2).sum(1).max())
        if P.cal=='platt': x=P.ab[0]*x+P.ab[1]
        return np.logaddexp(0,-x)*.999
    def first(s,T,a,j,lo,step=4096):                     # best proof of every tail as in best() of e38.py; heads in the order of the first link, until no later one can help
        V=np.full((3,len(T)),np.inf); act=np.arange(len(T)) # the third value, that of Lukasiewicz for the MRR, is not computed for chains
        for i in range(0,len(j),step):
            act=act[(a[i]+lo[i]<V[0,act])|(max(a[i],lo[i])<V[1,act])]
            if not len(act): break
            better(a[i:i+step],s.scores(T[act],j[i:i+step]),V,act); s.work+=len(act)*len(j[i:i+step])
        return V
    def scores(s,b,J=None):                              # scores of the last links into the tails b from the heads J
        P=s.P; H,hq=(s.H,s.hq) if J is None else (s.H[J],s.hq[J]); S=P.e[b]@H.T
        if P.model=='transe': S*=2; S-=P.sq[b][:,None]; S-=hq[None]; np.negative(S,out=S); np.maximum(S,1e-6,out=S); np.sqrt(S,out=S); np.negative(S,out=S)
        if P.cal=='platt': S*=np.float32(P.ab[0]); S+=np.float32(P.ab[1])
        return np.ascontiguousarray(S)
    def links(s,b,J=None): S=s.scores(b,J); degrees(S,False); return S       # and their costs
    def proofs(s,a):
        if not s.chain: return super().proofs(a)
        if a not in s.memo: s.memo[a]=front(quick(keys(s.A,s.row(a),False)))
        return s.memo[a]
    def row(s,a):                                        # the rows of all wanted answers are computed at once
        if a not in s.rows: w=np.array(sorted({a,*s.want}-set(s.rows))); s.rows.update(zip(w.tolist(),s.links(w).astype(float)))
        return s.rows[a]
    want=(); work=0
    def survivors(s,rows,k,extra=()):
        if not s.chain: return super().survivors(rows,k,extra)
        R=np.unique(np.r_[rows,np.argsort(s.s0)[:30],np.argsort(s.s1)[:30],np.array(extra,int)]); R=R[~np.isin(R,s.anc)]; s.want=R.tolist(); s.rows={}
        F=[s.proofs(a) for a in R]; off=np.cumsum([0]+[len(f) for f in F]); FF=np.vstack(F); FO=np.repeat(R,[len(f) for f in F]); T=bounds(s.A,FF,off,k); J=np.flatnonzero(T>s.least()); V=[FF];O=[FO]; z=(-np.log(np.expm1(T[J]))+1e-5).astype(np.float32)
        for b in s.B:                                    # heads whose bound is not above the least cost cannot give a proof that matters
            Z=s.scores(b,J); i,t=above(Z,z)
            if len(i): V.append(keys(s.A[J][i],np.logaddexp(0,-Z[t,i].astype(float)),False)); O.append(t+b.start)
        V=np.vstack(V); O=np.concatenate(O); w=~np.isin(O,s.anc); Z=np.unique(np.c_[O[w],V[w]],axis=0); s.kept=len(J); return Z[:,1:],Z[:,0].astype(int),R
if __name__=='__main__':
    how=sys.argv[1]; t0=time.time()
    if how=='check':
        name,cal,tp,n=sys.argv[2:5]+[int(sys.argv[5])]; P=prepare(Model(name,'complex',cal)); Qs=queries(P,n,tp); a=[label(P,q,tp) for q in Qs]; P.memo.clear(); e38.Query=Blocks; b=[label(P,q,tp) for q in Qs]
        L=('a','all_cert','all_strict','cvx_cert','cvx_strict','named'); d=sum(x[l]!=y[l] for x,y in zip(a,b) for l in L if 'a' in x); print(name,cal,tp,len(Qs),'queries, lists that differ:',d); assert d==0
        assert max(np.abs(np.array(x['drawn'])-y['drawn']).max() for x,y in zip(a,b) if 'a' in x)<.01
    else:
        folder,cal,tp,n=sys.argv[2:5]+[int(sys.argv[5])]; model=sys.argv[6] if len(sys.argv)>6 else 'complex'; e38.Query=Blocks; P=prepare(Bench('nell995',model,cal)); print(getattr(P,'ab',''),flush=True); X=published(folder,P,tp,n,0)
        def it():
            for j,(q,easy,hard,i) in enumerate(X):       # answers and hard answers are those of the published files
                e38.truth=lambda P,q: easy|hard
                e38.reached=lambda d,q: easy
                r=label(P,q,tp); yield dict(ds='nell995',cal=cal,model=model,tp=NM[tp],i=i,q=str(q),known=len(easy),**{k:v for k,v in r.items() if k in SMALL})
                if j%10==0: print(tp,j,round(time.time()-t0),flush=True)
        write(f'../results/e43_nell995_{model}_{cal}_{NM[tp]}.jsonl',it()); print('bench',model,cal,tp,round(time.time()-t0))
