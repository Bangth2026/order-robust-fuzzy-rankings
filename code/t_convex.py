"""Theorem 7 (convex generators): random check that partial sums of sorted degrees decide the relation exactly when h < 1, by comparison
with the linear programme, the two counterexamples for h >= 1, and the example of Theorem 7(d), and the bound of part (e). usage: t_convex.py"""
import numpy as np
from scipy.optimize import linprog
rng=np.random.default_rng(1)
def S(P,t): return np.maximum(t[:,None]-P[None],0).sum(1)
def lp(PA,Q,rel):                       # is there a mixture of PA with hinge sums at most those of Q, per relation
    M=[];b=[]
    for r in set(rel):
        i=np.array(rel)==r; t=np.append(Q[i],1.); M.append(np.array([S(P[i],t) for P in PA]).T); b.append(S(Q[i],t))
    M=np.vstack(M);b=np.concatenate(b); r=linprog(np.append(np.zeros(len(PA)),1),A_ub=np.hstack([M,-np.ones((len(M),1))]),b_ub=b,A_eq=[[1]*len(PA)+[0]],b_eq=[1],bounds=[(0,None)]*len(PA)+[(None,None)]); return r.fun<=1e-10
def single(PA,Q,rel):
    f=lambda x:np.concatenate([np.cumsum(np.sort(x[np.array(rel)==r])) for r in sorted(set(rel))])
    return any((f(P)>=f(Q)-1e-12).all() for P in PA)
for rel in ([0,0],[0,0,0],[0,0,1],[0,0,0,1],[0,1,2],[0,0,1,2],[0]*4,[0,0,1,1],[0]*5,[0,0,0,1,1]):
    n=c=d=0
    for _ in range(4000):
        g=rng.integers(8,60); Q=rng.integers(1,g,len(rel))/g; k=rng.integers(2,6)
        PA=np.clip(Q+rng.normal(0,.25,(k,len(rel))),1/g,1); PA=np.rint(PA*g)/g
        a,b=lp(PA,Q,rel),single(PA,Q,rel); assert a or not b; n+=1;c+=a;d+=a and not b
    print('links per relation',np.bincount(rel),'instances',n,'certified',c,'only by a mixture',d)
Q=np.array([.2,.4,.6,.8]); PA=np.array([[.2,.39,1,1],[.49,.49,.49,.5]]); print('four links: mixture',lp(PA,Q,[0]*4),'single',single(PA,Q,[0]*4))
Q=np.array([.4,.6,.4,.6]); PA=np.array([[.4,.55,1,1],[1,1,.4,.55]]); print('two and two: mixture',lp(PA,Q,[0,0,1,1]),'single',single(PA,Q,[0,0,1,1]))
q=np.array([.5,.7,.9]); p=np.array([.599,.599,1.]); lam=np.exp(np.linspace(0,7,4000))
with np.errstate(all='ignore'):
  for nm,g in dict(aa=lambda x:-np.log(x),dombi=lambda x:(1-x)/x,yager=lambda x:1-x).items():
    x=np.log(g(q)/g(q[:1])); y=np.log(np.maximum(g(p)/g(q[:1]),1e-300)); print(nm,'exponent >= 1: P at least as good for all',all(np.exp(l*y).sum()<=np.exp(l*x).sum()+1e-12 for l in lam))
n=0                                     # (e): cost(Q)>=cost(P)/(1+2e/D) for two links and random convex generators with kinks t
for _ in range(20000):
    a,b=np.sort(rng.uniform(0,1,2)); D=b-a; e=rng.uniform(0,D/2); x=(a+b)/2-e; t=np.append(rng.uniform(0,1,4),1.); w=rng.exponential(size=5); c=lambda d:(w*np.maximum(t-d,0)).sum()
    assert 2*c(x)<=(1+2*e/D)*(c(a)+c(b))+1e-12; n+=1
print('bound of part (e) holds in',n,'random cases')
for _ in range(300):                    # (e): for this pair the bound is the best factor: min cost(Q)/cost(P) over all convex generators, by a linear programme on kinks
    a,b=np.sort(rng.uniform(.02,1,2)); D=b-a
    if D<.02: continue
    for e in D*np.array([.4,.1,.01,.001]):
        x=(a+b)/2-e; t=np.union1d(np.linspace(0,1,41),[a,b,x,1.]); h=np.maximum(t-np.array([a,b,x])[:,None],0)
        r=linprog(h[0]+h[1],A_eq=[2*h[2]],b_eq=[1],bounds=[(0,None)]*len(t)); assert r.status==0 and abs(r.fun-1/(1+2*e/D))<1e-7,(r.fun,1/(1+2*e/D))
print('best factor of part (e) is 1/(1+2e/D): confirmed by linear programmes')
u=lambda x:np.maximum(.7-x,0); print('hinge at 0.7: cost P',u(p).sum().round(4),'cost Q',u(q).sum().round(4))
