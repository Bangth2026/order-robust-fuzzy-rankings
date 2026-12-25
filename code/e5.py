"""E5: certified pairs vs human judgement, and ScaleAsk learning curves (relation multiplier + relation constant scales)."""
import pickle,sys,json,collections,numpy as np
from scipy.stats import spearmanr
from scipy.optimize import linprog
from fit import *
PART=sys.argv[3]
R,D=pickle.load(open('../results/human.pkl','rb')); nR=2*len(R); n=sys.argv[1]; NS=int(sys.argv[2]); P,y=D[n]; y=np.array(y)
use=[i for i,p in enumerate(P) if p]; P=[P[i] for i in use]; y=y[use]
W=lambda w:.1+.9*(np.log(np.clip(w,.1,3))-np.log(.1))/(np.log(3)-np.log(.1))
def prune(p):
    g=collections.defaultdict(list)
    for r1,w1,r2,w2 in p: g[(r1,r2)].append((min(w1,3),min(w2,3)))
    o=[]
    for (r1,r2),v in g.items():
        m=-1
        for w1,w2 in sorted(set(v),reverse=True):
            if w2>m: o.append((r1,w1,r2,w2)); m=w2
    return o
P=[prune(p) for p in P]; L=[q for p in P for q in p]; off=np.cumsum([0]+[len(p) for p in P]); A=np.array(L,float); two=A[:,2]>=0
a=W(A[:,1]);b=np.where(two,W(np.where(two,A[:,3],3)),1.); i=np.arange(len(a)); r1=A[:,0].astype(int);r2=A[:,2].astype(int)
F=np.zeros((len(a),2*nR)); np.add.at(F,(i,r1),1);np.add.at(F,(i[two],r2[two]),1);np.add.at(F,(i,nR+r1),-np.log(a));np.add.at(F,(i[two],nR+r2[two]),-np.log(b[two]))
def links(q): return [(q[0],q[1])]+([(q[2],q[3])] if q[2]>=0 else [])
def ldom(p,q):  # p at least as good as q under every per-relation order-preserving scale
    q=list(q)
    if len(p)>len(q): return False
    c=collections.defaultdict(list);d=collections.defaultdict(list)
    for r,w in p:c[r].append(w)
    for r,w in q:d[r].append(w)
    return all(r in d and len(d[r])>=len(v) and all(x>=z for x,z in zip(sorted(v),sorted(d[r]))) for r,v in c.items())
LK=[[links(q) for q in p] for p in P]
def certlp(PA,q):
    keys=sorted({l for p in PA+[q] for l in p}); ix={k:j for j,k in enumerate(keys)}; m=len(keys)
    vec=lambda p:np.bincount([ix[l] for l in p],minlength=m).astype(float)
    M=[np.append(vec(q)-vec(p),1) for p in PA]
    for j in range(m-1):
        if keys[j][0]==keys[j+1][0]: z=np.zeros(m+1);z[j+1]=1;z[j]=-1;M.append(z)
    c=np.zeros(m+1);c[-1]=-1
    return -linprog(c,A_ub=np.array(M),b_ub=np.zeros(len(M)),bounds=[(0,1)]*m+[(None,None)],method='highs').fun<=1e-9
nl=[0,0]
def cert(i,j,full=True):
    for q in LK[j]:
        if any(ldom(p,q) for p in LK[i]): continue
        if not full: return False
        rel={r for r,_ in q}; PA=[p for p in LK[i] if {r for r,_ in p}<=rel]     # links outside q's relations can cost arbitrarily much
        if len(PA)<2: return False
        nl[0]+=1
        if not certlp(PA,q): return False
        nl[1]+=1
    return True
rng=np.random.default_rng(5); N=len(y); res=dict(ds=n,n=N)
I=rng.integers(0,N,3000);J=rng.integers(0,N,3000);k=y[I]>y[J];I,J=I[k],J[k]
if PART!='cert': I,J=I[:5],J[:5]
st=np.array([cert(i,j)*1-cert(j,i)*1 for i,j in zip(I,J)]); nom=-np.minimum.reduceat(F[:,nR:].sum(1),off[:-1])
ac=lambda s,m:float(((s[I]>s[J]+1e-9)+.5*(abs(s[I]-s[J])<=1e-9))[m].mean())
res.update(cert_share=float((st!=0).mean()),cert_acc=float((st[st!=0]==1).mean()),nominal_all=ac(nom,st==st),nominal_cert=ac(nom,st!=0),nominal_contested=ac(nom,st==0),lp=nl)
# --- asking
DL=float(sys.argv[4]) if len(sys.argv)>4 else 1.
d0=np.append(np.full(nR,.3),np.ones(nR)); budgets=[10,20,40,80,160,320]
def curve(strategy,seed):
    g=np.random.default_rng(seed); te=g.random(N)<.3; tr=np.flatnonzero(~te); pool=(g.choice(tr,3000),g.choice(tr,3000)); m=y[pool[0]]!=y[pool[1]]; pi,pj=pool[0][m],pool[1][m]
    if strategy!='random':
        pi,pj=pi[:2500],pj[:2500]; un=np.array([not(cert(i,j,False) or cert(j,i,False)) for i,j in zip(pi,pj)]); pi,pj=pi[un],pj[un]
    C=list(range(10)); av=np.ones(len(pi),bool); av[C]=False; o=[]
    def fitc(w=None,d=None):
        c=np.array(C); s=y[pi[c]]>y[pj[c]]; return scalefit(F,off,np.where(s,pi[c],pj[c]),np.where(s,pj[c],pi[c]),d0,1e-3,it=3,w=None if w is None else w/w.sum())
    for q,B in enumerate(budgets):
        while len(C)<B:
            need=min(B-len(C),max(10,len(C)//2)); z=np.flatnonzero(av)
            if strategy in('random','random_contested'): pick=z[:need]
            elif strategy=='dopt':       # greedy D-optimal design on the current best proofs
                d=fitc(); m,ar=cost_arg(F,off,d); X=F[ar[pi]]-F[ar[pj]]; t=X@d; pw=expit(t)*expit(-t)
                V=np.linalg.inv(np.eye(2*nR)*DL+(X[C]*pw[C,None]).T@X[C]); pick=[]; cand=z
                for _ in range(need):
                    XV=X[cand]@V; g_=pw[cand]*(XV*X[cand]).sum(1); h_=int(np.argmax(g_)); t_=cand[h_]; pick.append(t_)
                    v_=XV[h_]*np.sqrt(pw[t_]); V-=np.outer(v_,v_)/(1+np.sqrt(pw[t_])*v_@X[t_]); cand=np.delete(cand,h_)
            else:
                if strategy=='margin': S=[-cost_arg(F,off,fitc())[0]]
                else: S=[-cost_arg(F,off,fitc(g.exponential(size=len(C))))[0] for _ in range(8)]
                if strategy=='margin': sc=-abs(S[0][pi[z]]-S[0][pj[z]])
                else: v=np.mean([s[pi[z]]>s[pj[z]] for s in S],0); sc=-abs(v-.5)+1e-3*g.random(len(z))
                pick=[];seen=collections.Counter()
                for t in z[np.argsort(-sc)]:
                    if seen[pi[t]]+seen[pj[t]]==0: pick.append(t);seen[pi[t]]+=1;seen[pj[t]]+=1
                    if len(pick)==need: break
            C+=list(pick); av[pick]=False
        o.append(float(spearmanr(-cost_arg(F,off,fitc())[0][te],y[te])[0]))
    return o
res['budgets']=budgets
for s in([] if PART=='cert' else PART.split(',')): res[s]=[curve(s,z) for z in range(NS)]
json.dump(res,open(f'../results/e5_{n}_{PART}.json','w'))
print({k:v for k,v in res.items() if k not in('random','random_contested','margin','ask')}); 
for s in([] if PART=='cert' else PART.split(',')): print(s,np.mean(res[s],0).round(3))
