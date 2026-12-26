"""E8: ScaleAsk warm-started from a scale learned on the other six judgement sets (shared pairs removed)."""
import json,sys,numpy as np
from scipy.stats import spearmanr
from fit import *
import e7feat
n=sys.argv[1]; NS=int(sys.argv[2]); LAM=float(sys.argv[3]); sets=['MEN','SimLex','SimVerb','HyperLex','WS353','MTurk771','RW']
D={s:e7feat.build(s) for s in sets}; F,off,y,key=D[n]; ks=set(key); nR=F.shape[1]//2; rng=np.random.default_rng(1); d00=np.append(np.full(nR,.3),np.ones(nR))
Fs=[];os_=[0];PI=[];PJ=[];na=0
for s in sets:
    if s==n: continue
    f,o,yy,k=D[s]; ok=np.array([i for i,z in enumerate(k) if z not in ks]); i=rng.choice(ok,1500);j=rng.choice(ok,1500);m=yy[i]!=yy[j];i,j=i[m],j[m];t=yy[i]>yy[j]
    PI.append(np.where(t,i,j)+na);PJ.append(np.where(t,j,i)+na);na+=len(yy);os_+=list(o[1:]+os_[-1]);Fs.append(f)
prior=scalefit(np.vstack(Fs),np.array(os_),np.concatenate(PI),np.concatenate(PJ),d00,1e-3,it=5)
budgets=[0,10,20,40,80,160,320]; N=len(y); res=dict(ds=n,budgets=budgets,lam=LAM)
def curve(st,seed):
    g=np.random.default_rng(seed); te=g.random(N)<.3; tr=np.flatnonzero(~te); a,b=g.choice(tr,3000),g.choice(tr,3000); m=y[a]!=y[b]; pi,pj=a[m],b[m]; C=[];av=np.ones(len(pi),bool);o=[]
    def fitc(w=None):
        if not C: return prior
        c=np.array(C);s=y[pi[c]]>y[pj[c]]; return scalefit(F,off,np.where(s,pi[c],pj[c]),np.where(s,pj[c],pi[c]),prior,LAM,it=3,w=None if w is None else w/w.sum())
    for B in budgets:
        while len(C)<B:
            need=min(B-len(C),max(10,len(C)//2)); z=np.flatnonzero(av)
            if st=='random' or not C: pick=list(z[:need])
            else:
                S=[-cost_arg(F,off,fitc(g.exponential(size=len(C))))[0] for _ in range(8)]
                v=np.mean([s[pi[z]]>s[pj[z]] for s in S],0); sc=-abs(v-.5)+1e-3*g.random(len(z)); pick=[];seen=set()
                for t in z[np.argsort(-sc)]:
                    if pi[t] not in seen and pj[t] not in seen: pick.append(t);seen|={pi[t],pj[t]}
                    if len(pick)==need: break
            C+=pick;av[pick]=False
        o.append(float(spearmanr(-cost_arg(F,off,fitc())[0][te],y[te])[0]))
    return o
for st in('random','ask'): res[st]=[curve(st,z) for z in range(NS)]; print(n,LAM,st,np.mean(res[st],0).round(3),flush=True)
json.dump(res,open(f'../results/{"dev" if len(sys.argv)>4 else "e8"}_{n}.json' if len(sys.argv)<=4 else f'../results/dev8_{n}_{LAM}.json','w'))
