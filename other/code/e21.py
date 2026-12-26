"""E14: settling one query by path comparisons. Each answer 'path P is at least as strong as path Q' is a linear constraint on the scale,
so ScaleCert can be rerun on the scales that remain. Hidden truth: a t-norm from the Aczel-Alsina, Dombi or Yager family with random exponent."""
import sys,json,time
from fkg import *
n_=sys.argv[1]; NQ=int(sys.argv[2]); seed=int(sys.argv[3]); rng=np.random.default_rng(seed); x=load(n_); k=10; BUD=[0,2,5,10,20]; NC=int(sys.argv[4]) if len(sys.argv)>4 else 120; PILOT=len(sys.argv)>5; PRE='e18'; PILOT=False
if n_=='ppi5k': x=pd.concat([x,x.rename(columns=dict(h='t',t='h'))]).groupby(['h','r','t'],as_index=False).w.max()
G=FKG(x); rin=collections.defaultdict(list)
for h,r in G.out: rin[h].append(r)
inc=collections.defaultdict(list)
for h,r,t in zip(x.h.values,x.r.values,x.t.values): inc[t].append((h,r))
lastq=None
def query(tp):
    global lastq
    t0=time.time()
    while time.time()-t0<25:
        i=rng.integers(len(x)); h,r,t=x.h.values[i],x.r.values[i],x.t.values[i]
        if len(G.out[(h,r)][0])>200: continue
        if tp=='2i':
            c=inc[t]
            if len(c)<2: continue
            a,b=rng.choice(len(c),2,False); q=[(c[a][0],[c[a][1]]),(c[b][0],[c[b][1]])]
        else:
            if t not in rin: continue
            rs=[r,rng.choice(rin[t])]
            if tp=='3p':
                m=rng.choice(G.out[(t,rs[1])][0])
                if m not in rin or len(G.out[(h,r)][0])*len(G.out[(t,rs[1])][0])>2000: continue
                rs.append(rng.choice(rin[m]))
            q=[(h,rs)]
        lastq=q; A=answers(G,q)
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
    def sample(s,g,old,n=NC):
        ok=old[(old@s.C.T<=1e-9).all(1)] if len(s.C) else old
        if len(ok)>=n//2: return ok[-max(300,NC):]
        W=[]
        for _ in range(max(16,NC//10)):
            v,d=s.solve(g.normal(size=s.K))
            if d is None: return None
            W.append(d)
        W=np.maximum(np.array(W),0); mix=g.dirichlet(np.full(len(W),.25),n); return np.vstack([ok,mix@W,W])
def robust(co,N,off,a,C,n):
    """certified for every way of deleting one reply"""
    bad=(C[:,[a]]>C+1e-9).any(0); bad[a]=False; nb=int(bad.sum())
    if nb>=k: return False
    J=len(co.C); PA=N[off[a]:off[a+1]]
    for b in np.flatnonzero(~bad):
        if b==a: continue
        f=False
        for r in range(off[b],off[b+1]):
            if (PA<=N[r]).all(1).any(): continue
            A=PA-N[r]; K=co.K; M=np.vstack([np.hstack([co.C,np.zeros((J,1))]),np.hstack([-A,np.ones((len(A),1))])])
            def sol(keep):
                M_=M[keep]; return linprog(np.append(np.zeros(K),-1.),A_ub=M_,b_ub=np.zeros(len(M_)),A_eq=np.append(np.ones(K),0.)[None],b_eq=[1.],bounds=[(0,None)]*K+[(None,None)],method='highs')
            q=sol(slice(None))
            if q.status or -q.fun>1e-8: f=True;break
            for j in np.flatnonzero(np.abs(q.ineqlin.marginals[:J])>1e-9):
                z=np.ones(len(M),bool); z[j]=False; q=sol(z)
                if q.status or -q.fun>1e-8: f=True;break
            if f: break
        nb+=f
        if nb>=k: return False
    return True
def run(A,hid,strat,eps,g):
    global QT,KIND
    N,off,pt,nom,pn,D,pq=A; n=len(off)-1; K=N.shape[1]; own=np.repeat(np.arange(n),np.diff(off)); true=np.minimum.reduceat(pt,off[:-1]); co=Cone(K); D=D/np.maximum(D.sum(1,keepdims=True),1e-12)
    TAU=-eps*np.median(np.abs(pt-np.median(pt))) if eps<0 else 0; done=set(); out=[]; asked=set(); drop=0; q=0; red=lambda Z:np.minimum.reduceat(Z,off[:-1],axis=1); rep0=np.argsort(nom)[:k]
    for B in BUD:
        while q<B:
            tq=time.time()
            Z=D@N.T; C=red(Z); cen=C.mean(0); rep=np.argsort(cen)[:k]; best=np.array([off[a]+np.argmin(Z.mean(0)[off[a]:off[a+1]]) for a in range(n)])
            if strat=='random': c=[(g.integers(n),g.integers(n)) for _ in range(60)]
            else:
                fr=(C[:,rep][:,:,None]>C[:,None,:]+1e-9).mean(0); c=[(rep[i],b) for i,b in np.argwhere((fr>0)&(fr<1))]
            c0=c; fl_=lambda c:[(p,r) for p,r in c if own[p]!=own[r] and (p,r) not in asked and (r,p) not in asked and np.any(N[p]!=N[r]) and (strat=='random' or ((Z[:,p]<Z[:,r]-1e-9).any() and (Z[:,p]>Z[:,r]+1e-9).any()))]
            c=fl_([(best[a],best[b]) for a,b in c0])
            if not c and strat!='random':       # all best-proof questions used up: take the best proofs under single committee members
                for m_ in g.permutation(len(Z))[:25]:
                    bm=[off[a]+np.argmin(Z[m_,off[a]:off[a+1]]) for a in range(n)]; c+=fl_([(bm[a],bm[b]) for a,b in c0])
                c=list(set(c))
            q+=1
            if not c: continue
            if strat[:9]=='lookahead':
                f=np.array([(Z[:,p]<Z[:,r]).mean() for p,r in c]); o_=np.argsort(np.abs(f-.5)+1e-6*g.random(len(c)))
                seen=set();cd=[]
                for i_ in o_:
                    if c[i_] not in seen: seen.add(c[i_]);cd.append(i_)
                    if len(cd)==20: break
                X_=C[:,rep][:,:,None]>C[:,None,:]+1e-9; bv=(-1,)
                for i_ in cd:
                    m_=Z[:,c[i_][0]]<Z[:,c[i_][1]]; v_=0
                    for w_,mm in((m_.mean(),m_),(1-m_.mean(),~m_)):
                        if mm.any(): u_=X_[mm].any(0).sum(1); v_+=w_*((u_<k).sum()-1e-3*np.maximum(u_-k+1,0).sum())
                    if bv[0]==-1 or v_>bv[0]: bv=(v_,i_)
                p,r=c[bv[1]]
            elif strat=='regret':
                o_=C[:,rep][:,:,None]-C[:,None,:]; mr=o_.max(0); bc=None
                for i_,b in sorted(np.argwhere((fr>0)&(fr<1)).tolist(),key=lambda z:-mr[z[0],z[1]]):
                    m_=int(np.argmax(o_[:,i_,b])); a_=rep[i_]; z_=fl_([(best[a_],best[b])]) or fl_([(off[a_]+int(np.argmin(Z[m_,off[a_]:off[a_+1]])),off[b]+int(np.argmin(Z[m_,off[b]:off[b+1]])))])
                    if z_: bc=z_[0];break
                p,r=bc if bc else c[0]
            elif strat[:9]=='committee': f=[(Z[:,p]<Z[:,r]).mean() for p,r in c]; p,r=c[int(np.argmin(np.abs(np.array(f)-.5)+1e-6*g.random(len(c))))]
            elif strat=='margin': u=pn; p,r=c[int(np.argmin([abs(u[p]-u[r]) for p,r in c]))]
            else: p,r=c[g.integers(len(c))]
            asked.add((p,r)); s=pq[p]<=pq[r]
            pe=eps if eps>=0 else .5*np.exp(-abs(pt[p]-pt[r])/(TAU+1e-12)); fl=(g.random(3)<pe).sum()>=2 if strat.endswith('3') else g.random()<pe
            if fl: s=not s
            if not s:p,r=r,p
            co.C=np.vstack([co.C,N[p]-N[r]]); D2=co.sample(g,D)
            if D2 is None: co.C=co.C[:-1]; drop+=1
            else: D=D2
            QT.append(time.time()-tq)
        Z=D@N.T; C=red(Z); rep=np.argsort(C.mean(0))[:k]; rr=list(dict.fromkeys(list(rep)+(list(rep0) if eps==0 else []))); cset=set(); ext=[]; c_=0; ok=0; nl=0
        for a in rr:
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
                else:
                    done.add((a,b))
                    if B==10 and len(co.C):
                        t_=0
                        for r in range(off[b],off[b+1]):
                            PA=N[off[a]:off[a+1]]
                            if any((p<=N[r]).all() for p in PA): continue
                            one=False
                            for p in PA:
                                v,_=co.solve(np.zeros(K),(p-N[r])[None])
                                if v is not None and -v<=1e-8: one=True;break
                            t_=max(t_,1 if one else 2)
                        KIND[t_]+=1
            z=bad.sum()<k
            if z: cset.add(a)
            if a in rep: c_+=z; ok+=z and (true<true[a]-1e-12).sum()<k
        
        if ext: D=np.vstack([D,np.array(ext)])
        rc=rok=0
        if eps!=0 and B:
            for a in rep:
                z=robust(co,N,off,a,C,n); rc+=z; rok+=z and (true<true[a]-1e-12).sum()<k
        out.append((B,int(c_),int(ok),float(np.mean([(true<true[a]-1e-12).sum()<k for a in rep])),nl,int(rc),int(rok),len(cset&set(rep0)),float(np.mean([(true<true[a]-1e-12).sum()<k for a in rep0]))))
    return out,drop
f=dict(aa=lambda d,p:(-np.log(d))**p,dombi=lambda d,p:((1-d)/d)**p,yager=lambda d,p:(1-d)**p); R=[]; t0=time.time(); q=0
SEP=len(sys.argv)>5; PRE='e21'
def pos(q):      # proofs as (level of relation 1, level of relation 2), two different relations
    rl=[r for b in q for r in b[1]]
    if len(rl)!=2 or rl[0]==rl[1]: return None
    P=collections.defaultdict(set)
    if len(q)==1:
        for m,l in zip(*G.out[(q[0][0],rl[0])]):
            e=G.out.get((m,rl[1]))
            if e is not None:
                for t,l2 in zip(*e):
                    if t!=q[0][0]: P[t].add((l,l2))
    else:
        a,b=(dict(zip(*G.out[(h,r[0])])) for h,r in q)
        for t in a.keys()&b.keys():
            if t not in(q[0][0],q[1][0]): P[t].add((a[t],b[t]))
    return [np.array(sorted(P[t])) for t in sorted(P)]
SH=[z for z in('2p','2i','3p') if not(n_=='junyi' and z=='2i')]; 
if SEP: SH=['2p','2i']
PL=[(0,'committee')]; KIND=[0,0,0]; QT=[]
while q<NQ and time.time()-t0<1000:
    tp=SH[q%len(SH)]; A=query(tp); q+=1
    if A is None: continue
    fam=(list(f)+['steps'])[(q//len(SH))%4]; hs=[]
    for _ in range(2 if SEP else 1): p=float(np.exp(rng.normal(0,.7))); hs.append(f[fam](G.lv,p) if fam!='steps' else scales(G.K,G.u0,None,4,rng)[rng.integers(4)])
    g=np.random.default_rng(1000*seed+q); lev=lambda V:(lambda L:L[L<G.K-1])(np.unique(V))
    if not SEP:
        ts,V,off=pack(A); L=lev(V); N=cumcount(V,L); pt=hs[0][V].sum(1); pn=G.u0[V].sum(1); D0=np.array([-np.diff(np.append(u[L],0)) for u in scales(G.K,G.u0,None,200,g)]); nom=np.minimum.reduceat(pn,off[:-1]); UV=hs[0][V]/hs[0].max()   # V is sorted, weakest link first
        W_=dict(weak=(1,.5,.25),strong=(.25,.5,1)); w_=lambda z:(UV*np.array(W_[z] if V.shape[1]==3 else W_[z][:2] if z=='weak' else W_[z][1:])).sum(1)
        arr={'add':(N,off,pt,nom,pn,D0,pt),'weak':(N,off,w_('weak'),nom,pn,D0,w_('weak')),'strong':(N,off,w_('strong'),nom,pn,D0,w_('strong')),'biased':(N,off,pt,nom,pn,D0,UV[:,0]+1e-6*UV.sum(1))}
    else:
        P=pos(lastq)
        if P is None: continue
        V=np.vstack(P); off=np.cumsum([0]+[len(z) for z in P]); Ls=[lev(V[:,j]) for j in(0,1)]; pt=sum((hs[j]/hs[j].max())[V[:,j]] for j in(0,1)); pn=G.u0[V].sum(1); nom=np.minimum.reduceat(pn,off[:-1])
        U1,U2=scales(G.K,G.u0,None,200,g),scales(G.K,G.u0,None,200,g)[g.permutation(200)]; w=g.random(200)[:,None]; d_=lambda U,L:np.array([-np.diff(np.append(u[L],0)) for u in U])
        L=lev(V); N1=cumcount(V,L); N2=np.hstack([cumcount(V[:,[j]],Ls[j]) for j in(0,1)])
        if min(len(z) for z in Ls)==0: continue
        arr={'one':(N1,off,pt,nom,pn,d_(U1,L)),'sep':(N2,off,pt,nom,pn,np.hstack([w*d_(U1,Ls[0]),(1-w)*d_(U2,Ls[1])]))}
    for key,ar in arr.items():
        for eps,s in ([(-1e-9,'committee')] if key!='add' else [(0,'committee')]):
            o,dr=run(ar,None,s,eps,np.random.default_rng(1000*seed+q)); R.append(dict(ds=n_,q=q,seed=seed,tp=tp,fam=fam,mod=key,eps=eps,s=s,n=len(off)-1,drop=dr,o=o))
    json.dump(R,open(f'../results/{PRE}_{n_}_{seed}.json','w')); json.dump(dict(kind=KIND,qt=QT),open(f'../results/{PRE}k_{n_}_{seed}.json','w'))
d=pd.DataFrame([dict(tp=r['tp'],mod=r['mod'],eps=r['eps'],s=r['s'],B=b,c=c,w=c-o,rc=rc,rw=rc-rk,top=t,c0=c0,t0=t0_) for r in R for b,c,o,t,nl,rc,rk,c0,t0_ in r['o']]); print(n_,q,round(time.time()-t0),'drops',sum(r['drop'] for r in R)); print(d.groupby(['mod','eps','s','B'])[['c','w','rc','rw','top','c0']].mean().unstack().round(2).to_string())
