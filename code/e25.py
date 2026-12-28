"""E1, second run: longer sampling and strict certificates (an answer tied with b under every scale does not count as ahead of b). How many reported top-k answers survive every order-preserving scale"""
import sys,json,time
from fkg import *
n=sys.argv[1]; NQ=int(sys.argv[2]); rng=np.random.default_rng(7)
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
res=open(f'../results/e25_{n}.jsonl','w')
Us={rho:scales(K,G.u0,rho,200,rng) for rho in(None,1.1,1.25,1.5,2,4)}
for tp in('2p','3p','2i','pi'):
    got=0;tries=0;t0=time.time()
    while got<NQ and tries<60*NQ and time.time()-t0<700:
        tries+=1;q=query(tp)
        if q is None: continue
        try: A=answers(G,q)
        except MemoryError: continue
        if not(20<=len(A)<=1500): continue
        ts,V,off=pack(A); lv=G.lv
        base=cost(G.u0,V,off); W=lv[V]
        red=lambda z:np.maximum.reduceat(z,off[:-1])
        alt=dict(product=np.exp(-base),godel=red(W.min(1)),luk=red(W.sum(1)),hamacher=red(1/(1+(1/W-1).sum(1))),yager2=red(-np.sqrt(((1-W)**2).sum(1))),
                 schweizer=red(-(1/W**2).sum(1)),frank=red(np.log10(1+np.prod(10**W-1,1)/9**(W.shape[1]-1))))
        T=topk(base,k); rows=np.flatnonzero(T)
        if len(rows)>60: continue
        got+=1; rec=dict(ds=n,tp=tp,n=len(A),top=len(rows),ties=int((np.unique(np.round(base[rows],9),return_counts=True)[1]>1).sum()))
        for a,s in alt.items():
            t=topk(-s,k); rec['j_'+a]=float((t&T).sum()/(t|T).sum()); rec['c_'+a]=float((t&T).sum()/T.sum())
        for rho in (None,):
            ts,V2,off2,S,out,nlp,mix=cert_query(G,A,k,rho,Us[rho],rows)
            poss=(out!=1).sum(1); cert=poss<k                    # possible beaters
            fall=np.zeros(len(rows),bool)
            for s in S: fall|=((s[None]<s[rows][:,None]-1e-9).sum(1)>=k)
            assert not (fall&cert).any()
            if rho is None:
                tie=np.zeros_like(out,bool)
                for i,b in np.argwhere(out==1):
                    a=rows[i]
                    if a==b or abs(base[a]-base[b])>1e-9: continue
                    PA=V[off[a]:off[a+1]]; tie[i,b]=all(any((q>=p).all() for q in V[off[b]:off[b+1]]) for p in PA)
                W2=np.sort(W,1); nev=np.zeros_like(tie)
                for i,b in np.argwhere(out==1):
                    a=rows[i]
                    if a==b: continue
                    PA=W2[off[a]:off[a+1]]
                    nev[i,b]=not all(((PA>=q).all(1)&(PA>q).any(1)).any() for q in W2[off[b]:off[b+1]])
                rec['never']=float(((poss+nev.sum(1))<k).mean())
                rec['strict']=float(((poss+tie.sum(1))<k).mean()); rec['tied']=float(((poss+tie.sum(1)>=k)&cert).mean())
            rec[f'cert_{rho}']=float(cert.mean()); rec[f'fall_{rho}']=float(fall.mean()); rec[f'lp_{rho}']=nlp; rec[f'mix_{rho}']=mix
        res.write(json.dumps(rec)+'\n')
    print(n,tp,got,tries,round(time.time()-t0,1),flush=True)
