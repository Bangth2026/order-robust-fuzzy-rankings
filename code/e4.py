"""E4: human graded ratings as judgements; ConceptNet 5.7 proofs of one or two links."""
import pickle,sys,json,warnings
import numpy as np
from scipy.stats import spearmanr
from fit import *
R,D=pickle.load(open('../results/human.pkl','rb')); nR=2*len(R); n=sys.argv[1]; P,y=D[n]; y=np.array(y)
use=[i for i,p in enumerate(P) if p]; P=[P[i] for i in use]; y=y[use]; rng=np.random.default_rng(3)
norm=dict(ukge=lambda w:.1+.9*(np.log(np.clip(w,.1,3))-np.log(.1))/(np.log(3)-np.log(.1)),linear=lambda w:np.clip(w,.1,3)/3,ratio=lambda w:w/(1+w),maxlog=lambda w:np.clip(np.log1p(w)/np.log1p(10),0,1))
# flatten, then keep proofs not dominated by another with same relation pair (order kept inside class)
L=[];off=[0]
import collections
def prune(p):      # inside one relation pair both scales are shared, so a dominated proof never matters
    g=collections.defaultdict(list)
    for r1,w1,r2,w2 in p: g[(r1,r2)].append((w1,w2))
    o=[]
    for (r1,r2),v in g.items():
        v=sorted(set(v),reverse=True); m=-1
        for w1,w2 in v:
            if w2>m: o.append((r1,w1,r2,w2)); m=w2
    return o
raw=np.array([len(p) for p in P]); GBX=np.zeros((len(P),2*nR+2))
for i,p in enumerate(P):
    for r1,w1,r2,w2 in p:
        if r2<0: GBX[i,r1]=max(GBX[i,r1],w1)
        else: GBX[i,nR+r1]+=1;GBX[i,nR+r2]+=1
    GBX[i,-1]=len(p);GBX[i,-2]=any(q[2]<0 for q in p)
P=[prune(p) for p in P]
for p in P: L+=p;off.append(len(L))
A=np.array(L,float);off=np.array(off);two=A[:,2]>=0
red=lambda z:np.maximum.reduceat(z,off[:-1])
S={}
for m,f in norm.items():
    a=f(A[:,1]);b=np.where(two,f(np.where(two,A[:,3],1)),1.)
    S[m+'/product']=red(a*b);S[m+'/godel']=red(np.minimum(a,b));S[m+'/luk']=red(np.maximum(a+b-1,0));S[m+'/hamacher']=red(a*b/(a+b-a*b))
S['hops']=red(-two.astype(float)); S['nproofs']=np.log1p(raw)
W=norm['ukge']; a=W(A[:,1]);b=np.where(two,W(np.where(two,A[:,3],1)),1.)
kn=np.array([.1,W(np.array(.5)),W(np.array(1.)),W(np.array(2.)),1.0]); J=len(kn)-1
def feats(kind):
    Ba,Bb=basis(a,kn),basis(b,kn)
    if kind=='shared': return Ba+Bb, np.maximum(np.diff(np.log(kn)),1e-6)
    if kind=='relonly':      # one constant cost per relation, degrees ignored
        F=np.zeros((len(a),nR)); i=np.arange(len(a)); np.add.at(F,(i,A[:,0].astype(int)),1); np.add.at(F,(i[two],A[two,2].astype(int)),1); return F,np.full(nR,.5)
    if kind=='relmult':      # relation multiplier on the shared nominal scale plus relation constant
        F=np.zeros((len(a),2*nR)); i=np.arange(len(a)); r1=A[:,0].astype(int);r2=A[:,2].astype(int)
        np.add.at(F,(i,r1),1);np.add.at(F,(i[two],r2[two]),1);np.add.at(F,(i,nR+r1),-np.log(a));np.add.at(F,(i[two],nR+r2[two]),-np.log(b[two])); return F,np.full(2*nR,.5)
    # scale per relation (direction kept) plus an intercept = cost of a full-degree link of that relation
    F=np.zeros((len(a),nR*(J+1))); i=np.arange(len(a)); r1=A[:,0].astype(int); r2=A[:,2].astype(int)
    for j in range(J):
        F[i,r1*(J+1)+j]+=Ba[:,j]; F[i[two],r2[two]*(J+1)+j]+=Bb[two,j]
    F[i,r1*(J+1)+J]+=1;F[i[two],r2[two]*(J+1)+J]+=1
    return F,np.tile(np.append(np.maximum(np.diff(np.log(kn)),1e-6),.3),nR)
def pairs(ix,m):
    i=rng.choice(ix,m);j=rng.choice(ix,m);k=y[i]!=y[j];i,j=i[k],j[k];s=y[i]>y[j];return np.where(s,i,j),np.where(s,j,i)
fold=rng.permutation(len(y))%5
res=dict(ds=n,n=len(y))
for kind in('shared','relonly','relmult','perrel'):
    F,d0=feats(kind); s=np.zeros(len(y)); lamb=[]
    for f in range(5):
        tr=np.flatnonzero(fold!=f); inn=rng.random(len(tr))<.25; best=None
        for lam in(1e-5,1e-3):
            pi,pj=pairs(tr[~inn],6000); d=scalefit(F,off,pi,pj,d0,lam,it=4); v=spearmanr(-cost_arg(F,off,d)[0][tr[inn]],y[tr[inn]])[0]
            if best is None or v>best[0]: best=(v,lam)
        pi,pj=pairs(tr,9000); d=scalefit(F,off,pi,pj,d0,best[1],it=8); c=-cost_arg(F,off,d)[0]
        s[fold==f]=np.argsort(np.argsort(c))[fold==f]/len(c); lamb.append(best[1])
    S['fit_'+kind]=s; res['lam_'+kind]=lamb
from sklearn.ensemble import HistGradientBoostingRegressor as H
g=np.zeros(len(y))
for f in range(5): g[fold==f]=H(max_iter=150,learning_rate=.05,min_samples_leaf=10,random_state=0).fit(GBX[fold!=f],y[fold!=f]).predict(GBX[fold==f])
S['gbdt']=g
for k,v in S.items(): res[k]=float(spearmanr(v,y)[0])
base=max((k for k in S if '/' in k),key=lambda k:res[k]); B=[]
for _ in range(1000):
    z=rng.integers(0,len(y),len(y)); B.append(spearmanr(S['fit_perrel'][z],y[z])[0]-spearmanr(S[base][z],y[z])[0])
res['best_fixed']=base; res['gain']=[res['fit_perrel']-res[base],*map(float,np.quantile(B,[.025,.975]))]
json.dump(res,open(f'../results/e4_{n}.json','w')); print({k:(round(v,3) if isinstance(v,float) else v) for k,v in res.items()})
