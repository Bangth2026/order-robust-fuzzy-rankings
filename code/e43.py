"""E43 (Section 6.3, Table S8i). The published test queries of Ren and Leskovec (2020) for NELL995, a graph with 63,361 entities. The labels are those of e38.py. The matrix
of all links of one relation has four billion entries there and does not fit into memory, so it is computed in blocks of tails; nothing is dropped or rounded beyond e38.py.
usage: e43.py bench folder map shape queries [model]     folder is made by prep_nell.py; writes ../results/e43_nell995_model_map_shape.jsonl
       e43.py check name map shape queries               compares with the labels of e38.py on a small graph"""
import sys; from e42 import *
import e38
class Blocks(Query):                                     # Query of e38.py without the matrix of last links
    def __init__(s,P,q,tp,size=2000):
        s.chain=False
        if tp=='i2': super().__init__(P,q,tp); return
        assert tp in('p2','pi') and P.cal in('sigmoid','platt'); N=P.N; s.N=N; s.P=P; s.size=size; s.anc=sorted({h for h,_ in q}); s.al=np.delete(np.arange(N),s.anc); s.memo={}; s.L=None
        c=P.cost(np.array([q[0][0]]),q[0][1][0])[:,0]; r=q[0][1][1]; z=P.r[r]; e=P.e; d=P.d
        s.H=e+z if P.model=='transe' else np.hstack([e[:,:d]*z[:d]-e[:,d:]*z[d:],e[:,:d]*z[d:]+e[:,d:]*z[:d]]); s.hq=(s.H*s.H).sum(1); B=[slice(i,min(i+size,N)) for i in range(0,N,size)]; s.B=B
        if tp=='p2':
            s.A=c.astype(float)[:,None]; s.mid=np.arange(N); o=[]
            for b in B: L=s.links(b); o.append([best(s.A,s.mid,L,h) for h in(0,1,2)])
            s.s0,s.s1,s.s2=(np.concatenate([x[h] for x in o]) for h in(0,1,2)); s.chain=True
        else:
            V=[];own=[]; y=P.cost(np.array([q[1][0]]),q[1][1][0])[:,0].astype(float); s.chain=False
            for b in B:
                Pf,K=extend(c,s.links(b),400); assert (K>0).all(),'front too long'; mid=np.repeat(np.arange(b.start,b.stop),K); V.append(np.hstack([np.vstack([Pf[j,:K[j]] for j in range(len(K))]),y[mid][:,None]])); own.append(mid)
            s.V=-np.sort(-np.vstack(V),1); s.own=np.concatenate(own); s.at=np.searchsorted(s.own,np.arange(N+1))
            def low(x): o=np.full(N,np.inf); np.minimum.at(o,s.own,x); return o
            s.s0,s.s1,s.s2=low(s.V.sum(1)),low(s.V[:,0]),low(-np.expm1(-s.V).sum(1))
        for x in(s.s0,s.s1,s.s2): x[s.anc]=np.inf
    def links(s,b,J=None):                               # costs of the last links into the tails b from the heads J
        P=s.P; H,hq=(s.H,s.hq) if J is None else (s.H[J],s.hq[J]); S=P.e[b]@H.T
        if P.model=='transe': S*=2; S-=P.sq[b][:,None]; S-=hq[None]; np.negative(S,out=S); np.maximum(S,1e-6,out=S); np.sqrt(S,out=S); np.negative(S,out=S)
        if P.cal=='platt': S*=np.float32(P.ab[0]); S+=np.float32(P.ab[1])
        S=np.ascontiguousarray(S); degrees(S,False); return S
    def proofs(s,a):
        if not s.chain: return super().proofs(a)
        if a not in s.memo: s.memo[a]=front(quick(keys(s.A,s.row(a),False)))
        return s.memo[a]
    def row(s,a):                                        # the block of the first pass is computed again, so that all costs of a link agree to the last digit
        if a not in s.rows: b=s.B[a//s.size]; L=s.links(b); s.rows.update({t:L[t-b.start].astype(float) for t in s.want if b.start<=t<b.stop}); s.rows.setdefault(a,L[a-b.start].astype(float))
        return s.rows[a]
    rows=None; want=()
    def survivors(s,rows,k,extra=()):
        if not s.chain: return super().survivors(rows,k,extra)
        R=np.unique(np.r_[rows,np.argsort(s.s0)[:30],np.argsort(s.s1)[:30],np.array(extra,int)]); R=R[~np.isin(R,s.anc)]; s.want=R.tolist(); s.rows={}
        F=[s.proofs(a) for a in R]; off=np.cumsum([0]+[len(f) for f in F]); FF=np.vstack(F); FO=np.repeat(R,[len(f) for f in F]); T=bounds(s.A,FF,off,k); J=np.flatnonzero(T>0); V=[FF];O=[FO]
        for b in s.B:                                    # heads whose bound is 0 cannot give a proof that matters
            L=s.links(b,J); i,t=scan(s.A[J],np.arange(len(J)),T[J],L)
            if len(i): V.append(keys(s.A[J][i],L[t,i].astype(float),False)); O.append(t+b.start)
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
