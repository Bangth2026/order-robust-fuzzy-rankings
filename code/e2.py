"""E2/E3: held-out graded judgements = direct degree of (h,r*,t); score from two-link proofs only."""
import sys,json,time,itertools
from fkg import *
from fit import *
n=sys.argv[1]; NT=int(sys.argv[2]); rng=np.random.default_rng(11); x=load(n)
if n=='ppi5k': x=pd.concat([x,x.rename(columns=dict(h='t',t='h'))]).groupby(['h','r','t'],as_index=False).w.max()
rel=[r for r,c in x.r.value_counts().items() if c>=(300 if n!='junyi' else 1)][:14]
out={r:{h:dict(zip(g.t,g.w)) for h,g in x[x.r==r].groupby('h')} for r in rel}
def task(rs,r1,r2,maxh=220):
    hs=[h for h in out[rs] if len(out[rs][h])>=8 and h in out[r1]]; hs=[hs[i] for i in rng.permutation(len(hs))]
    Q=[]
    for h in hs:
        tg=out[rs][h]; C=collections.defaultdict(list)
        for m,w1 in out[r1][h].items():
            e=out[r2].get(m)
            if not e: continue
            if len(e)<len(tg): it=((t,e[t]) for t in e if t in tg)
            else: it=((t,e[t]) for t in tg if t in e)
            for t,w2 in it:
                if t!=h: C[t].append((w1,w2))
        if len(C)<8 or len(set(tg[t] for t in C))<2: continue
        L=[];y=[]
        for t in list(C)[:60]:
            V=np.unique(np.array(C[t]),axis=0); V=V[pareto((V*1e6).astype(np.int64))] if len(V)>1 else V; L.append(V);y.append(tg[t])
        Q.append((L,np.array(y)))
        if len(Q)>=maxh: break
    return Q
def flat(Q,k1,k2,same,s):
    V=np.vstack([v for L,_ in Q for v in L]); off=np.cumsum([0]+[len(v) for L,_ in Q for v in L])
    B1,B2=basis(V[:,0],k1),basis(V[:,1],k2); F=B1+B2 if same else np.hstack([B1,B2])
    pi=[];pj=[];qi=[];o=0
    for q,(L,y) in enumerate(Q):
        i,j=np.nonzero(y[:,None]>y[None]+1e-9)
        if s and len(i)>s: z=rng.choice(len(i),s,False);i,j=i[z],j[z]
        pi+=list(i+o);pj+=list(j+o);qi+=[q]*len(i);o+=len(y)
    return V,off,F,np.array(pi),np.array(pj),np.array(qi)
def conc(s,pi,pj,qi):   # s: larger better; mean over queries of pairwise concordance (ties 1/2)
    c=(s[pi]>s[pj]+1e-12)+.5*(np.abs(s[pi]-s[pj])<=1e-12); k=np.bincount(qi); return (np.bincount(qi,c)[k>0])/k[k>0]
l=lambda W:-np.log(W)
FAM=dict(godel=lambda W,p:W.min(1),product=lambda W,p:W.prod(1),luk=lambda W,p:W.sum(1),
 hamacher=lambda W,p:-(1/W-1).sum(1),aczel=lambda W,p:-(l(W)**p).sum(1),yager=lambda W,p:-((1-W)**p).sum(1),dombi=lambda W,p:-((1/W-1)**p).sum(1),schweizer=lambda W,p:-(np.sign(p)*(1-W**p)).sum(1),)
PG=dict(aczel=[.1,.25,.5,.75,1,1.5,2,3,5,8],yager=[.1,.25,.5,.75,1,1.5,2,3,5,8],dombi=[.1,.25,.5,.75,1,1.5,2,3,5,8],schweizer=[-8,-4,-2,-1,-.5,.25,.5,1,2,4])
res=open(f'../results/e2_{n}.jsonl','w'); t0=time.time()
if 1:
    TS=[(a,b,c) for a in rel for b in rel for c in rel]; same=[t for t in TS if t[0]==t[1]==t[2]]; oth=[t for t in TS if t not in same]; oth=[oth[i] for i in rng.permutation(len(oth))]; TS=same+oth
done=0
for rs,r1,r2 in TS:
    if done>=NT or time.time()-t0>float(sys.argv[3]): break
    Q=task(rs,r1,r2)
    if len(Q)<40: continue
    done+=1; ntr=len(Q)//2; tr,te=Q[:ntr],Q[ntr:]
    rec=dict(ds=n,rs=int(rs),r1=int(r1),r2=int(r2),nq=len(Q))
    Vt,ot,_,pi,pj,qi=flat(tr,[0,1],[0,1],True,150); Ve,oe,_,ei,ej,eq=flat(te,[0,1],[0,1],True,600)
    red=lambda z,o:np.maximum.reduceat(z,o[:-1])
    per={}
    for f in FAM:
        ps=PG.get(f,[None]); sc=[conc(red(FAM[f](Vt,p),ot),pi,pj,qi).mean() for p in ps]; p=ps[int(np.argmax(sc))]
        s=red(FAM[f](Ve,p),oe); per[f]=conc(s,ei,ej,eq); rec['te_'+f]=per[f].mean(); rec['tr_'+f]=max(sc)
    bf=max(('tr_'+f,f) for f in FAM); best=max(FAM,key=lambda f:rec['tr_'+f]); rec['te_bestfam']=rec['te_'+best]; per['bestfam']=per[best]
    for nm,same in(('fit1',True),('fit2',False)):
        if nm=='fit2' and r1==r2 and False: continue
        J=10; k1=knots(np.concatenate([Vt[:,0],Vt[:,1]]) if same else Vt[:,0],J); k2=k1 if same else knots(Vt[:,1],J)
        # rebuild features on the same pairs
        mk=lambda V:(basis(V[:,0],k1)+basis(V[:,1],k2)) if same else np.hstack([basis(V[:,0],k1),basis(V[:,1],k2)])
        Ft,Fe=mk(Vt),mk(Ve); nz=lambda k:-np.diff(l(np.maximum(k,1e-3)))
        d0=np.maximum(nz(k1) if same else np.concatenate([nz(k1),nz(k2)]),1e-6)
        fold=qi%3; sc=[]
        lams=[1e-4,1e-2,1.]
        for lam in lams:
            a=fold!=0; dd=scalefit(Ft,ot,pi[a],pj[a],d0,lam); b=~a; q2=np.unique(qi[b],return_inverse=True)[1]
            sc.append(conc(-cost_arg(Ft,ot,dd)[0],pi[b],pj[b],q2).mean())
        tr_=[]; d=scalefit(Ft,ot,pi,pj,d0,lams[int(np.argmax(sc))],trace=tr_); s=-cost_arg(Fe,oe,d)[0]
        per[nm]=conc(s,ei,ej,eq); rec['te_'+nm]=per[nm].mean(); rec['it_'+nm]=len(tr_); rec['mono_'+nm]=bool(np.all(np.diff(tr_)<=0))
        if same: d1=d;kk=k1
    # certified vs contested pairs under the order-only family (common order)
    lv=np.unique(np.append(Ve,1.)); Li=np.sort(np.searchsorted(lv,Ve),1).astype(np.int64)
    ce=np.zeros(len(ei),int)
    for z,(i,j) in enumerate(zip(ei,ej)):
        A,B=Li[oe[i]:oe[i+1]],Li[oe[j]:oe[j+1]]
        f=lambda X,Y:all(any(dom(p,q) for p in X) for q in Y)
        u,v=f(A,B),f(B,A); ce[z]=2 if u and v else 1 if u else -1 if v else 0
    rec['share_cert']=float((abs(ce)==1).mean()); rec['share_tie']=float((ce==2).mean()); rec['acc_cert']=float((ce==1).sum()/max(1,(abs(ce)==1).sum()))
    c0=ce==0
    if c0.sum()>50:
        for f in list(FAM)+['fit1']:
            s=red(FAM[f](Ve,PG[f][int(np.argmax([conc(red(FAM[f](Vt,p),ot),pi,pj,qi).mean() for p in PG[f]]))] if f in PG else None),oe) if f in FAM else -cost_arg(basis(Ve[:,0],kk)+basis(Ve[:,1],kk),oe,d1)[0]
            rec['cont_'+f]=float(((s[ei]>s[ej]+1e-12)+.5*(abs(s[ei]-s[ej])<=1e-12))[c0].mean())
    for f in('product','godel','bestfam','fit2'):
        z=per['fit1']-per[f]; b=z[rng.integers(0,len(z),(1000,len(z)))].mean(1); rec['d_'+f]=[float(z.mean()),float(np.quantile(b,.025)),float(np.quantile(b,.975))]
    res.write(json.dumps(rec)+'\n');res.flush()
print(n,done,round(time.time()-t0))
