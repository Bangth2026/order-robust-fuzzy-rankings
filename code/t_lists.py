"""Proposition 3: one scale under which all answers that are not certified win at once.
(a) the scale of the proof is built for all answers a on small sets of levels and checked against every undominated proof; (b) the two examples, by linear programme;
the example for convex generators after Proposition 3: each rival can win, both together cannot."""
import itertools,random
from fractions import Fraction as Fr
from scipy.optimize import linprog
dom=lambda p,q:all(x>=y for x,y in zip(p,q))
def undominated(P,L,m): return [q for q in itertools.combinations_with_replacement(range(L+1),m) if not any(dom(p,q) for p in P)]
def two(P,L):                                  # links are levels 0..L, level L is the degree 1
    P=sorted(p for p in set(P) if not any(q!=p and dom(q,p) for q in P)); n=len(P); p=[x[0] for x in P]; r=[x[1] for x in P]
    end=p[-1]==r[-1]; top=r[0]==L              # C=2: a_1>...>a_n>=1, b_j=2-a_j
    a=[Fr(2) if j==0 and top else 1+Fr(n-j-(1 if end else 0),n+1) for j in range(n)]; b=[2-x for x in a]
    def u(d):
        for j in range(n):
            if d<=p[j]: return a[j]
        for j in range(n-1,-1,-1):
            if d<=r[j]: return b[j]
        return Fr(0)
    return u
def three(P,L):
    w=(Fr(2),Fr(1),Fr(3)); return lambda d:sum(w[i] for i in range(3) if P[0][i]<L and d<=P[0][i])
random.seed(1); N=0
for m,build in((2,two),(3,three)):
    for L in range(1,7):
        A=list(itertools.combinations_with_replacement(range(L+1),m))
        fam=[(x,) for x in A] if m==3 else [c for k in(1,2,3) for c in itertools.combinations(A,k)]+[tuple(random.sample(A,min(len(A),k))) for k in(4,5,6) for _ in range(300)]
        for P in fam:
            U=undominated(P,L,m)
            if not U: continue
            u=build(P,L); v=[u(d) for d in range(L+1)]; assert all(x>=y for x,y in zip(v,v[1:])) and v[-1]==0,(P,v)
            c=min(sum(v[d] for d in p) for p in P); assert all(sum(v[d] for d in q)<c for q in U),(P,L,v); N+=1
def gap(P,Q,L):
    cnt=lambda p:[sum(d<=t for d in p) for t in range(L)]; A=[[x-y for x,y in zip(cnt(q),cnt(p))]+[1] for q in Q for p in P]
    r=linprog([0]*L+[-1],A_ub=A,b_ub=[0]*len(A),A_eq=[[1]*L+[0]],b_eq=[1],bounds=[(0,None)]*L+[(None,None)]); return -r.fun
for P,Q,L in(([(0,3,5),(1,3,4)],[(0,4,4),(1,1,5),(2,2,2)],5),([(1,2,2,3)],[(0,0,3,3),(2,2,2,2)],3)):
    assert all(gap(P,[q],L)>1e-6 for q in Q) and gap(P,Q,L)<1e-9
def cgap(P,Q):                                 # largest z with cost(Q)+z<=cost(P) for all Q, convex generators as sums of max(t-d,0)
    T=sorted({d for p in [P]+Q for d in p}|{1.}); S=lambda p:[sum(max(t-d,0) for d in p) for t in T]
    r=linprog([0]*len(T)+[-1],A_ub=[[x-y for x,y in zip(S(q),S(P))]+[1] for q in Q],b_ub=[0]*len(Q),A_eq=[[1]*len(T)+[0]],b_eq=[1],bounds=[(0,None)]*len(T)+[(None,None)]); return -r.fun
P,Q=(.2,.5),[(.1,.7),(.3,.3)]
assert all(cgap(P,[q])>1e-3 for q in Q) and abs(cgap(P,Q))<1e-9; print('example for convex generators confirmed')
print('scale of the proof checked for',N,'answers; both examples confirmed')
