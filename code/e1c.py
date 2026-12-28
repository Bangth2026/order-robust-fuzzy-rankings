"""E1, third run (Table 4, Fig. 2). Five independent samples of queries per graph and shape, no time limit: a sample ends after NQ kept
queries or 200*NQ draws. Every draw that is not kept is counted with its reason. Adds the class of convex generators: a is certified against b
if each proof Q of b has a proof P of a whose partial sums of sorted degrees are all at least those of Q (exact for up to three links, Theorem 6).
usage: e1c.py graph NQ seed"""
import sys,json,time
from fkg import *
n=sys.argv[1]; NQ=int(sys.argv[2]); seed=int(sys.argv[3]); rng=np.random.default_rng(seed)
x=load(n)
if n in('ppi5k',): x=pd.concat([x,x.rename(columns=dict(h='t',t='h'))]).groupby(['h','r','t'],as_index=False).w.max()
G=FKG(x); TOL=tol(n); k=10; K=G.K; print(n,len(x),K,flush=True)
prob=x.w.values; keys=list(G.out); rin=collections.defaultdict(set)
for h,r in keys: rin[h].add(r)
def rndedge(): 
    i=rng.integers(len(x)); return x.h.values[i],x.r.values[i],x.t.values[i]
inc=collections.defaultdict(list)
for h,r,t in zip(x.h.values,x.r.values,x.t.values): inc[t].append((h,r))
def query(tp):
    h,r,t=rndedge()
    if tp in('2p','3p'):
        rs=[r]
        for _ in range(int(tp[0])-1):
            if t not in rin: return None
            r=rng.choice(sorted(rin[t])); ts=G.out[(t,r)][0]; t=rng.choice(ts); rs.append(r)
        return [(h,rs)]
    if tp=='2i':
        c=inc[t]; 
        if len(c)<2: return None
        a,b=rng.choice(len(c),2,False); return [(c[a][0],[c[a][1]]),(c[b][0],[c[b][1]])]
    if tp=='pi':
        if t not in rin: return None
        r2=rng.choice(sorted(rin[t])); z=rng.choice(G.out[(t,r2)][0]); c=[e for e in inc[z] if e!=(t,r2)]
        if not c: return None
        b=c[rng.integers(len(c))]; return [(h,[r,r2]),(b[0],[b[1]])]
def topk(s,k):   # competition ranking on cost, ties kept
    r=(s[None]<s[:,None]-TOL).sum(1); return r<k
LIM=400000   # largest number of partial proofs in one step of the expansion
class Big(Exception): pass
def reach(G,h,rels):
    cur={h:np.zeros((1,0),int)}
    for r in rels:
        nxt=collections.defaultdict(list); c=0
        for m,P in cur.items():
            e=G.out.get((m,r))
            if e is None: continue
            c+=len(P)*len(e[0])
            if c>LIM: raise Big
            for t,l in zip(*e): nxt[t].append(np.hstack([P,np.full((len(P),1),l)]))
        cur={}
        for t,L in nxt.items():
            V=np.unique(np.sort(np.vstack(L),1),axis=0); cur[t]=V[pareto(V)] if len(V)>1 else V
    return cur
import fkg; fkg.reach=reach
@nb.njit(cache=True)
def convex(C,off,A,B,e):   # out[i,j]: every proof of B[j] has a proof of A[i] with partial sums at least as large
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
g2=np.random.default_rng(5); PE=1+g2.exponential(1,99); lvc=np.clip(G.lv,1e-9,1)
UC=np.array([[(-np.log(lvc))**p,((1-lvc)/lvc)**p,(1-lvc)**p][i%3] for i,p in enumerate(PE)])
res=open(f'../results/e1c_{n}_{seed}.jsonl','w'); REJ=[]
Us={rho:scales(K,G.u0,rho,200,rng) for rho in(None,1.1,1.25,1.5,2,4)}
for tp in('2p','3p','2i','pi'):
    got=0;tries=0;t0=time.time(); rj=collections.Counter()
    while got<NQ and tries<200*NQ:
        tries+=1;q=query(tp)
        if q is None: rj['none']+=1; continue
        try: A=answers(G,q)
        except Big: rj['big']+=1; continue
        if len(A)<20: rj['few']+=1; continue
        if len(A)>1500: rj['many']+=1; continue
        ts,V,off=pack(A); lv=G.lv
        base=cost(G.u0,V,off); W=lv[V]
        red=lambda z:np.maximum.reduceat(z,off[:-1])
        alt=dict(product=np.exp(-base),godel=red(W.min(1)),luk=red(W.sum(1)),hamacher=red(1/(1+(1/W-1).sum(1))),yager2=red(-np.sqrt(((1-W)**2).sum(1))),
                 schweizer=red(-(1/W**2).sum(1)),frank=red(np.log10(1+np.prod(10**W-1,1)/9**(W.shape[1]-1))))
        T=topk(base,k); rows=np.flatnonzero(T)
        if len(rows)>60: rj['ties']+=1; continue
        got+=1; rec=dict(ds=n,tp=tp,n=len(A),top=len(rows),ties=int((np.unique(np.round(base[rows],9),return_counts=True)[1]>1).sum()))
        for a,s in alt.items():
            t=topk(-s,k); rec['j_'+a]=float((t&T).sum()/(t|T).sum()); rec['c_'+a]=float((t&T).sum()/T.sum())
        CS=np.cumsum(W,1); al=np.arange(len(A)); M1=convex(CS,off,rows,al,TOL); M2=convex(CS,off,al,rows,TOL).T; nc=(~M1).sum(1); tc=(M1&M2).sum(1)-1
        cv=nc<k; rec['cvx']=float(cv.mean()); rec['cvx_strict']=float((nc+tc<k).mean()); rec['pair']=float(M1.mean())
        st=[]
        for i,u in enumerate(UC):
            c=cost(u,V,off); c=np.minimum(c,1.) if i%3==2 else c; st.append([(c<c[a]-1e-9*(1+abs(c[a]))).sum()<k for a in rows])
        st=np.mean(st,0); assert (st[cv]==1).all(),(st[cv].min()); rec['cvx_c']=cv.tolist(); rec['cvx_p']=st.round(3).tolist()
        for rho in Us:
            ts,V2,off2,S,out,nlp,mix=cert_query(G,A,k,rho,Us[rho],rows)
            poss=(out!=1).sum(1); cert=poss<k                    # possible beaters
            fall=np.zeros(len(rows),bool)
            for s in S: fall|=((s[None]<s[rows][:,None]-1e-9).sum(1)>=k)
            assert not (fall&cert).any()
            if rho is None:
                assert (cv|~cert).all(); rec['ord_c']=cert.tolist()
                tie=np.zeros_like(out,bool)
                for i,b in np.argwhere(out==1):
                    a=rows[i]
                    if a==b or abs(base[a]-base[b])>1e-9: continue
                    PA=V[off[a]:off[a+1]]; tie[i,b]=all(any((q>=p).all() for q in V[off[b]:off[b+1]]) for p in PA)
                rec['strict']=float(((poss+tie.sum(1))<k).mean()); rec['tied']=float(((poss+tie.sum(1)>=k)&cert).mean())
            rec[f'cert_{rho}']=float(cert.mean()); rec[f'fall_{rho}']=float(fall.mean()); rec[f'lp_{rho}']=nlp; rec[f'mix_{rho}']=mix
        res.write(json.dumps(rec)+'\n')
    REJ.append(dict(ds=n,tp=tp,seed=seed,got=got,tries=tries,**rj)); json.dump(REJ,open(f'../results/e1c_rej_{n}_{seed}.json','w'))
    print(n,tp,got,tries,round(time.time()-t0,1),flush=True)
