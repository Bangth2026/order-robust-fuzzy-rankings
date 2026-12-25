"""E7: transfer of a scale learned on one judgement set to another (relation multiplier + constant), word pairs shared by both sets removed from training."""
import json,sys,io,contextlib,numpy as np
from scipy.stats import spearmanr
from fit import *
sets=['MEN','SimLex','SimVerb','HyperLex','WS353','MTurk771','RW']; import pickle,e7feat
D={n:e7feat.build(n) for n in sets}; rng=np.random.default_rng(1); out={}
for a in sets:
    for b in sets:
        F,off,y,key=D[a]; Fb,ob,yb,kb=D[b]
        if a==b: continue
        kbs=set(kb); ok=np.array([i for i,k in enumerate(key) if k not in kbs]); i=rng.choice(ok,9000);j=rng.choice(ok,9000);m=y[i]!=y[j];i,j=i[m],j[m];s=y[i]>y[j]
        nR=F.shape[1]//2; d=scalefit(F,off,np.where(s,i,j),np.where(s,j,i),np.append(np.full(nR,.3),np.ones(nR)),1e-3,it=5)
        out[a+'>'+b]=float(spearmanr(-cost_arg(Fb,ob,d)[0],yb)[0])
json.dump(out,open('../results/e7.json','w'))
for a in sets: print(a.ljust(9),[round(out.get(a+'>'+b,np.nan),3) for b in sets])
