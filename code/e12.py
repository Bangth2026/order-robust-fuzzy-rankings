"""E12: is a certificate more than a large margin? Pairs from (i) direct-link tasks on PPI5k/CN15k (order only) and (ii) human ratings (order within relations)."""
import sys,json,collections,numpy as np,pickle
src=sys.argv[1]; rng=np.random.default_rng(9)
def summarise(cert,margin,agree,ok,grp):
    """cert bool, margin = |log-score gap|, agree = share of alternative t-norms with the same sign, ok = nominal order correct (1/.5/0)"""
    n=cert.sum(); c=float(ok[cert].mean()); g=float(ok[~cert].mean())
    top=np.argsort(-(margin+1e-9*rng.random(len(margin))))[:n]; m=float(ok[top].mean()); ag=np.argsort(-(agree+1e-6*rng.random(len(agree))))[:n]
    q=np.quantile(margin,np.linspace(0,1,11)); b=np.clip(np.searchsorted(q,margin,side='right')-1,0,9); d=[];w=[]
    for k in range(10):
        x,z=(b==k)&cert,(b==k)&~cert
        if x.sum()>=10 and z.sum()>=10: d.append(ok[x].mean()-ok[z].mean());w.append(min(x.sum(),z.sum()))
    return dict(share=float(n/len(cert)),acc_cert=c,acc_open=g,acc_margin=m,acc_agree=float(ok[ag].mean()),matched=float(np.average(d,weights=w)) if d else None,overlap=float(cert[top].mean()))
def boot(cert,margin,agree,ok,grp,B=300):
    s=summarise(cert,margin,agree,ok,grp); u,ix=np.unique(grp,return_inverse=True); mem=[np.flatnonzero(ix==i) for i in range(len(u))]; o=[]
    for _ in range(B):
        z=np.concatenate([mem[i] for i in rng.integers(0,len(u),len(u))]); t=summarise(cert[z],margin[z],agree[z],ok[z],None); o.append([t['acc_cert']-t['acc_margin'],t['matched'] if t['matched'] is not None else np.nan,t['acc_cert']-t['acc_open']])
    s['ci_vs_margin'],s['ci_matched'],s['ci_vs_open']=[np.nanquantile(np.array(o)[:,i],[.025,.975]).tolist() for i in range(3)]; s['n']=len(cert); return s
T=[lambda W:W.min(1),lambda W:W.sum(1),lambda W:-(1/W-1).sum(1),lambda W:-((1-W)**2).sum(1),lambda W:-(1/W**2).sum(1),lambda W:-((-np.log(W))**.5).sum(1),lambda W:-((-np.log(W))**2).sum(1)]
if src in('ppi5k','cn15k'):
    sys.argv=['e2.py',src,'0','0']; exec(open('e2.py').read().split("l=lambda W")[0]); C=[];M=[];G_=[];O=[];K=[]; import time; t0=time.time()
    TS=[(a,b,c) for a in rel for b in rel for c in rel]; TS=[t for t in TS if len(set(t))==1]+[TS[i] for i in rng.permutation(len(TS))]; done=0
    for t in TS:
        if done>=30 or time.time()-t0>100: break
        Q=task(*t,maxh=120)
        if len(Q)<40: continue
        done+=1
        for qn,(L,y) in enumerate(Q):
            i=rng.integers(0,len(y),12);j=rng.integers(0,len(y),12);sc=np.array([[f(v).max() for f in T]+[v.prod(1).max()] for v in L]); k=[np.sort(v,1) for v in L]
            for a,b in zip(i,j):
                if y[a]==y[b]: continue
                f=lambda X,Y:all(any((p>=q).all() for p in X) for q in Y); s=np.log(sc[a,-1]/sc[b,-1])
                u,v=f(k[a],k[b]),f(k[b],k[a])
                if u and v: continue
                C.append(u or v);M.append(abs(s));sg=np.sign(s);G_.append(np.mean(np.sign(sc[a,:7]-sc[b,:7])==sg));O.append(.5 if s==0 else float((s>0)==(y[a]>y[b])));K.append(f'{t}-{qn}')
    r=boot(*map(np.array,(C,M,G_,O,K)))
else:
    sys.argv=['e5.py',src,'1','cert']; code=open('e5.py').read(); exec(code[:code.index('rng=np.random.default_rng(5)')]); y=np.array(y); N=len(y); use_=use
    import e7feat; ks=e7feat.words(src); 
    I=rng.integers(0,N,6000);J=rng.integers(0,N,6000);m=y[I]>y[J];I,J=I[m],J[m]
    Wm=np.c_[a,b]; sc=np.array([np.maximum.reduceat(f(Wm),off[:-1]) for f in T]+[np.maximum.reduceat(Wm.prod(1),off[:-1])]); s=np.log(sc[-1][I]/sc[-1][J]); cc=np.array([cert(i,j)*1-cert(j,i)*1 for i,j in zip(I,J)]); sg=np.sign(s)
    ok=np.where(s==0,.5,(s>0)*1.); r=boot(cc!=0,abs(s),np.mean([np.sign(sc[k][I]-sc[k][J])==sg for k in range(7)],0),ok,np.array([hash(ks[use[i]]) for i in I]))
json.dump(r,open(f'../results/e12_{src}.json','w')); print(src,{k:np.round(v,3) if v is not None else v for k,v in r.items()})
