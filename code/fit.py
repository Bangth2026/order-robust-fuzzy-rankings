"""ScaleFit: learn an order-preserving scale (one per class) by majorise-minimise on pairwise judgements.
data: F (proofs x dim) basis features, off (answer->proofs), pairs (i better than j)"""
import numpy as np
from scipy.special import expit
from scipy.optimize import minimize
def knots(l,J):
    k=np.unique(np.quantile(l,np.linspace(0,1,J))); return np.unique(np.append(k,1.0))
def basis(l,k):
    """u(l)=sum_j d_j*B_j(l), B_j ramps from 1 at k_j down to 0 at k_{j+1}; any d>=0 gives a non-increasing u with u(1)=0"""
    B=np.zeros((len(l),len(k)-1))
    for j in range(len(k)-1): B[:,j]=np.clip((k[j+1]-l)/(k[j+1]-k[j]),0,1)
    return B
def cost_arg(F,off,d,c0=None):
    c=F@d if c0 is None else F@d+c0; m=np.minimum.reduceat(c,off[:-1]); n=np.diff(off)
    idx=np.flatnonzero(c<=np.repeat(m,n)+1e-12); a=np.repeat(np.arange(len(n)),n)[idx]
    first=np.full(len(n),-1); first[a[::-1]]=idx[::-1]; return m,first
def loss(F,off,pi,pj,w,d,d0,lam,Fi=None,c0=None,ci0=0.):
    m,ar=cost_arg(F,off,d,c0); ci=m[pi] if Fi is None else Fi@d+ci0
    z=ci-m[pj]; L=(w*np.logaddexp(0,z)).sum()+lam*((d-d0)**2).sum()
    s=w*expit(z); g=(s@(F[ar[pi]] if Fi is None else Fi))-(s@F[ar[pj]])+2*lam*(d-d0); return L,g
def _mm(F,off,pi,pj,w,d,d0,lam,it,c0,trace):
    L=loss(F,off,pi,pj,w,d,d0,lam,c0=c0)[0]; trace.append(L)
    for _ in range(it):
        _,ar=cost_arg(F,off,d,c0); Fi=F[ar[pi]]; ci0=0. if c0 is None else c0[ar[pi]]
        r=minimize(lambda z:loss(F,off,pi,pj,w,z,d0,lam,Fi,c0,ci0),d,jac=True,method='L-BFGS-B',bounds=[(0,None)]*len(d),options=dict(maxiter=40))
        Ln=loss(F,off,pi,pj,w,r.x,d0,lam,c0=c0)[0]
        if Ln>L-1e-7: break
        d,L=r.x,Ln; trace.append(L)
    return d,L
def scalefit(F,off,pi,pj,d0,lam=1e-3,it=15,w=None,trace=None,c0=None,starts=None):
    """starts: list of initial coefficient vectors (e.g. fixed scalings); the fit with the lowest training loss is kept"""
    w=np.full(len(pi),1/len(pi)) if w is None else w; best=None
    for s in (starts or [d0]):
        a=min((loss(F,off,pi,pj,w,s*a,s*a,0,c0=c0)[0],a) for a in 2.**np.arange(-4,9))[1]; tr=[]
        d,L=_mm(F,off,pi,pj,w,s*a,s*a if starts is None else d0,lam,it,c0,tr)
        if best is None or L<best[1]: best=(d,L,tr)
    if trace is not None: trace+=best[2]
    return best[0]
