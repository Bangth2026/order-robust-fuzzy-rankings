"""Theorem 2: one concrete triple of degrees on which whole power families agree and a strict t-norm disagrees; LP check"""
import numpy as np
p,q2,q1=.6,.62,.05
G=dict(aczel_alsina=lambda d:-np.log(d),dombi=lambda d:(1-d)/d,yager=lambda d:1-d)
lam=np.exp(np.linspace(-9,6,4000))
for n,g in G.items():
    r=g(np.array([p,q1,q2])); r=r/r.max(); ok=(2*r[0]**lam<=r[1]**lam+r[2]**lam+1e-15).all(); print(n,'condition g(p)^2<=g(q1)g(q2):',r[0]**2<=r[1]*r[2],'all lambda:',ok)
print('min:',p,'>',q1,'; product',p*p,q1*q2,'; hidden generator u(q1)=1.1,u(p)=1,u(q2)=.05 ->',2,'>',1.15)
