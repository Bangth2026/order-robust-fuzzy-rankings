"""E10: word-disjoint evaluation, source removal, model ladder."""
import pickle,sys,json,numpy as np
from scipy.stats import spearmanr
from sklearn.ensemble import HistGradientBoostingRegressor as H
from fit import *
v,n=sys.argv[1],sys.argv[2]; nR=42; rows=[r for r in pickle.load(open(f'../results/g_{v}.pkl','rb'))[n] if r[4]>0]; rng=np.random.default_rng(4)
y=np.array([r[2] for r in rows]); wa=[r[0] for r in rows]; wb=[r[1] for r in rows]; words=sorted(set(wa)|set(wb)); ix={w:i for i,w in enumerate(words)}; ia=np.array([ix[w] for w in wa]);ib=np.array([ix[w] for w in wb])
off=np.cumsum([0]+[len(r[3]) for r in rows]); A=np.array([q for r in rows for q in r[3]],float); two=A[:,2]>=0; raw=np.array([r[4] for r in rows])
UK=lambda w:.1+.9*(np.log(np.clip(w,.1,3))-np.log(.1))/(np.log(3)-np.log(.1))
norm=dict(ukge=UK,linear=lambda w:np.clip(w,.1,3)/3,ratio=lambda w:w/(1+w),maxlog=lambda w:np.clip(np.log1p(w)/np.log1p(10),0,1)); red=lambda z:np.maximum.reduceat(z,off[:-1]); S={}
S={k:np.array([r[5][k] for r in rows]) for k in rows[0][5]}
S['hops']=red(-two.astype(float));S['nproofs']=np.log1p(raw)
try:
    E=pickle.load(open('../results/nb.pkl','rb')); S['numberbatch']=np.array([float(E[a]@E[b]) if a in E and b in E else 0. for a,b in zip(wa,wb)])
except FileNotFoundError: pass
a=UK(A[:,1]);b=np.where(two,UK(np.where(two,A[:,3],3)),1.); la,lb=-np.log(a),-np.log(b); kn=np.array([.1,UK(np.array(.5)),UK(np.array(1.)),UK(np.array(2.)),1.]); J=4; Ba,Bb=basis(a,kn),basis(b,kn); i=np.arange(len(a)); r1=A[:,0].astype(int);r2=A[:,2].astype(int); h=1.+two
def per(cols_a,cols_b):
    k=cols_a.shape[1]; F=np.zeros((len(a),nR*k))
    for j in range(k): np.add.at(F,(i,r1*k+j),cols_a[:,j]); np.add.at(F,(i[two],r2[two]*k+j),cols_b[two,j])
    return F
one=np.ones((len(a),1)); g0=np.maximum(np.diff(np.log(kn)),1e-6)
M=dict(one_shape=(Ba+Bb*two[:,None],g0),one_shape_const=(np.hstack([Ba+Bb*two[:,None],h[:,None]]),np.append(g0,.3)),
 rel_shape=(per(Ba,Bb),np.tile(g0,nR)),rel_const=(per(one,one),np.full(nR,.3)),rel_const_oneshape=(np.hstack([per(one,one),Ba+Bb*two[:,None]]),np.append(np.full(nR,.3),g0)),rel_affine=(per(np.c_[one,la],np.c_[one,lb]),np.tile([.3,1.],nR)),rel_full=(per(np.c_[Ba,one],np.c_[Bb,one]),np.tile(np.append(g0,.3),nR)))
G=np.zeros((len(y),3*nR+2)); an=np.repeat(np.arange(len(y)),np.diff(off)); d_=~two
np.maximum.at(G,(an[d_],r1[d_]),a[d_]); np.maximum.at(G,(an[two],nR+r1[two]),a[two]*b[two]); np.maximum.at(G,(an[two],2*nR+r2[two]),a[two]*b[two]); G[:,-1]=raw; G[:,-2]=S['hops']
sp=[]
for s in range(4):
    z=rng.random(len(words))<.5; sp+=[(z[ia]&z[ib],~z[ia]&~z[ib]),(~z[ia]&~z[ib],z[ia]&z[ib])]
res={k:[] for k in list(S)+list(M)+['gbdt','gbdt_mono']}; loss_={}; P={k:np.full((len(sp),len(y)),np.nan) for k in M}
st1=[np.maximum(np.diff(np.log(np.maximum(norm[m](np.array([.1,.5,1.,2.,3.])),1e-3))),1e-6) for m in norm]; cst=[float(-np.log(norm[m](np.array(3.)))) for m in norm]
MS=lambda fn:[fn(s_,c_) for s_,c_ in list(zip(st1,cst))+[(g0,.3)]]; J_=lambda s_,c_:np.append(s_,c_+1e-3)
LM=float(sys.argv[3]) if len(sys.argv)>3 else 1e-3
STARTS=dict(rel_shape=MS(lambda s_,c_:np.tile(s_,nR)),rel_const=MS(lambda s_,c_:np.full(nR,c_+1e-3)),rel_const_oneshape=MS(lambda s_,c_:np.append(np.full(nR,c_+1e-3),s_)),rel_affine=[np.tile(z_,nR) for z_ in([.3,1.],[.01,1.],[1.,1.],[1.,.3],[.3,.3])],rel_full=MS(lambda s_,c_:np.tile(J_(s_,c_),nR)),one_shape=st1,one_shape_const=[np.append(s_,c_+1e-3) for s_,c_ in zip(st1,cst)]+[np.append(g0,.3)])
sr=lambda s,m:float(spearmanr(s[m],y[m])[0])
for q,(tr,te) in enumerate(sp):
    for k in S: res[k].append(sr(S[k],te))
    t=np.flatnonzero(tr); pi=rng.choice(t,5000);pj=rng.choice(t,5000);m=y[pi]!=y[pj];pi,pj=pi[m],pj[m];u=y[pi]>y[pj];pi,pj=np.where(u,pi,pj),np.where(u,pj,pi)
    for k,(F,d0) in M.items():
        d=scalefit(F,off,pi,pj,d0,LM,it=6,starts=STARTS.get(k)); c=-cost_arg(F,off,d)[0]; res[k].append(sr(c,te))
        if k in P: P[k][q]=c
    res['gbdt'].append(sr(H(max_iter=120,learning_rate=.05,min_samples_leaf=10,random_state=0).fit(G[tr],y[tr]).predict(G),te))
    res['gbdt_mono'].append(sr(H(max_iter=120,learning_rate=.05,min_samples_leaf=10,random_state=0,monotonic_cst=[1]*G.shape[1]).fit(G[tr],y[tr]).predict(G),te))
fx=[k for k in S if '/' in k]; bf=max(fx,key=lambda k:np.mean(res[k])); W=len(words); bn=max((k for k in S if k.startswith('nor_')),key=lambda k:np.mean(res[k]))
from scipy.stats import rankdata
CP=[('rel_const_oneshape','rel_const'),('rel_full',bf),('rel_affine',bf),('one_shape_const',bf),('one_shape_const','ukge/product'),('rel_const_oneshape',bf),('rel_full','rel_const_oneshape'),('rel_affine','rel_const_oneshape'),('rel_const_oneshape','rel_shape'),('rel_full',bn),('rel_const_oneshape','one_shape_const')]
get=lambda k,q:P[k][q] if k in P else S[k]; need=sorted({k for c in CP for k in c}); bt=[]
for _ in range(400):   # resample words; all eight directions; models are not refitted
    c=rng.multinomial(W,np.ones(W)/W); w=c[ia]*c[ib]; o={k:[] for k in need}
    for q,(tr,te) in enumerate(sp):
        z=np.repeat(np.flatnonzero(te),w[te])
        if len(z)<10: continue
        ry=rankdata(y[z])
        for k in need: o[k].append(np.corrcoef(rankdata(get(k,q)[z]),ry)[0,1])
    bt.append([np.nanmean(o[a])-np.nanmean(o[b]) for a,b in CP])
bt=np.array(bt); ci={f'{a}|{"bf" if b==bf else "nor" if b==bn else b}':[float(np.mean(res[a])-np.mean(res[b])),*map(float,np.nanquantile(bt[:,i],[.025,.975]))] for i,(a,b) in enumerate(CP)}
out=dict(v=v,n=n,N=len(y),ntest=float(np.mean([te.sum() for _,te in sp])),best_fixed=bf,best_nor=bn,ci=ci,**{k:float(np.mean(r)) for k,r in res.items()})
json.dump(out,open(f'../results/e19_{v}_{n}_{LM}.json','w'))
