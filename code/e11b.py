"""E11: expert ratings of exercise pairs (Junyi) as judgements on two-link answers. Relations: prerequisite, similarity, difficulty; both directions."""
import pandas as pd,numpy as np,json,collections
from scipy.stats import spearmanr
from sklearn.ensemble import HistGradientBoostingRegressor as H
from fit import *
y0=pd.concat([pd.read_csv('../data/jy/relationship_annotation_%s.csv'%s) for s in('training','testing')]).drop_duplicates(['Exercise_A','Exercise_B'])
rows=list(zip(y0.Exercise_A,y0.Exercise_B,y0.Prerequisite_avg/9,y0.Similarity_avg/9,y0.Difficulty_avg/9)); nr=3; adj=collections.defaultdict(dict)
for e,(a,b,*w) in enumerate(rows):
    adj[a].setdefault(b,[]).extend((r,w[r],e) for r in range(3)); adj[b].setdefault(a,[]).extend((r+3,w[r],e) for r in range(3))
rng=np.random.default_rng(0); L=[];off=[0];y=[];own=[]
for e,(a,b,p,*_) in enumerate(rows):
    pr=[(r1,w1,(r2+3)%6,w2,e1,e2) for m in adj[a].keys()&adj[b].keys() for r1,w1,e1 in adj[a][m] for r2,w2,e2 in adj[b][m]]
    if not pr: continue
    L+=pr;off.append(len(L));y.append(p);own.append(e)
A=np.array(L,float);off=np.array(off);y=np.array(y);own=np.array(own);N=len(y); r1,r2=A[:,0].astype(int),A[:,2].astype(int);a,b=np.maximum(A[:,1],1e-3),np.maximum(A[:,3],1e-3); an=np.repeat(np.arange(N),np.diff(off)); i=np.arange(len(a))
pre=(r1==0)&(r2==0)
def best(s,m=None):
    o=np.full(N,-1e9); k=slice(None) if m is None else m; np.maximum.at(o,an[k],s[k]); return o
S=dict(product=best(np.log(a*b),pre),godel=best(np.minimum(a,b),pre),luk=best(a+b,pre),hamacher=best(-(1/a+1/b),pre),all_product=best(np.log(a*b)),sim_product=best(np.log(a*b),(r1%3==1)&(r2%3==1)),all_godel=best(np.minimum(a,b)),nproofs=np.diff(off).astype(float))
kn=np.array([1/9,3/9,5/9,7/9,1.]);Ba,Bb=basis(a,kn),basis(b,kn);one=np.ones((len(a),1));g0=np.diff(np.log(kn))
def per(ca,cb):
    k=ca.shape[1];F=np.zeros((len(a),6*k))
    for j in range(k): np.add.at(F,(i,r1*k+j),ca[:,j]);np.add.at(F,(i,r2*k+j),cb[:,j])
    return F
M=dict(one_shape=(Ba+Bb,g0),rel_const=(per(one,one),np.full(6,.3)),rel_shape=(per(Ba,Bb),np.tile(g0,6)),rel_const_oneshape=(np.hstack([per(one,one),Ba+Bb]),np.append(np.full(6,.3),g0)),rel_affine=(per(np.c_[one,-np.log(a)],np.c_[one,-np.log(b)]),np.tile([.3,1.],6)),rel_full=(per(np.c_[Ba,one],np.c_[Bb,one]),np.tile(np.append(g0,.3),6)))
G=np.full((N,37),0.); np.maximum.at(G,(an,r1*6+r2),a*b); G[:,36]=np.diff(off)
D={k:[] for k in list(S)+list(M)+['gbdt']}; KEEP=[]
for rep in range(3):
    fold=rng.permutation(N)%5; pred={k:np.zeros(N) for k in list(M)+['gbdt']}
    for f in range(5):
        te=fold==f;hid=np.isin(A[:,4],own[te])|np.isin(A[:,5],own[te]); t=np.flatnonzero(~te&(np.add.reduceat(~hid*1,off[:-1])>0))
        pi=rng.choice(t,5000);pj=rng.choice(t,5000);m=np.abs(y[pi]-y[pj])>1e-9;pi,pj=pi[m],pj[m];u=y[pi]>y[pj];pi,pj=np.where(u,pi,pj),np.where(u,pj,pi)
        for k,(F,d0) in M.items():
            # proofs using a hidden test rating are switched off during training by a large fixed cost column
            tr_=[]; d=scalefit(F,off,pi,pj,d0,1e-3,it=5,c0=hid*1e3,trace=tr_); pred[k][te]=-cost_arg(F,off,d)[0][te]; (rep==0 and f==0) and print(k,tr_[0],tr_[-1],d.round(2))
        pred['gbdt'][te]=H(max_iter=120,learning_rate=.05,min_samples_leaf=10,random_state=0).fit(G[~te],y[~te]).predict(G[te])
    for k in S: D[k].append(np.mean([spearmanr(S[k][fold==f],y[fold==f])[0] for f in range(5)]))
    KEEP.append((fold.copy(),pred))
    for k in pred: D[k].append(np.mean([spearmanr(pred[k][fold==f],y[fold==f])[0] for f in range(5)]))
    last=pred
ex=sorted({e for e in own for e in rows[e][:2]}); ei={e:i for i,e in enumerate(ex)}; xa=np.array([ei[rows[e][0]] for e in own]);xb=np.array([ei[rows[e][1]] for e in own]); W=len(ex)
CP=[('rel_full','product'),('rel_full','all_product'),('rel_full','sim_product'),('rel_const_oneshape','all_product'),('rel_full','rel_const_oneshape'),('rel_const_oneshape','one_shape')]; B=[]
from scipy.stats import rankdata
for _ in range(400):     # exercises are resampled; correlations are taken within folds and averaged, as in the point estimate
    c=rng.multinomial(W,np.ones(W)/W); w=c[xa]*c[xb]; o={}
    for k in {k for p in CP for k in p}:
        v=[]
        for fold,pred in KEEP:
            for f in range(5):
                z=np.repeat(np.flatnonzero(fold==f),w[fold==f]); v.append(np.corrcoef(rankdata((S[k] if k in S else pred[k])[z]),rankdata(y[z]))[0,1])
        o[k]=np.mean(v)
    B.append([o[a]-o[b] for a,b in CP])
B=np.array(B); out={k:float(np.mean(v)) for k,v in D.items()}; out.update(N=N,ci={f'{a}|{b}':[out[a]-out[b],*np.quantile(B[:,i],[.025,.975]).tolist()] for i,(a,b) in enumerate(CP)})
json.dump(out,open('../results/e11b.json','w')); print({k:np.round(v,3) for k,v in out.items() if k!='ci'}); print({k:np.round(v,3) for k,v in out['ci'].items()})
