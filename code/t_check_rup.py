"""Checks a clausal (RUP) refutation without a SAT solver, and the excluding scales in integer arithmetic. usage: t_check_rup.py prefix [k]   (k: also check the scales of Supplement S5)"""
import sys,json,itertools,numpy as np,numba as nb
pre=sys.argv[1]; C=[list(map(int,l.split()[:-1])) for l in open(pre+'.cnf') if l[0]!='p']; n=max(abs(x) for c in C for x in c)
if len(sys.argv)>2:
    k=int(sys.argv[2])
    V=np.array(list(itertools.product((-1,0,1),repeat=k))); U=json.load(open(pre+'.scales.json')); m=len(U)
    for u,c in zip(U,C[-m:]): assert min(u)>=0 and sorted(-x for x in c)==[i+1 for i in range(3**k) if V[i]@np.array(u)<=0]
    print('scales checked',m)
P=[]
for l in open(pre+'.drat'):
    w=l.split()
    if not w or w[0]=='d': continue
    P.append([int(x) for x in w if x!='0'])
if not P: P=[[]]                      # refuted by unit propagation alone
A=C+P; off=np.cumsum([0]+[len(c) for c in A]); L=np.array([x for c in A for x in c],dtype=np.int64); idx=lambda x:2*abs(x)-(x>0)
@nb.njit
def run(off,L,n,first):
    N=len(off)-1; cnt=np.zeros(2*n+2,np.int64)
    for x in L: cnt[2*abs(x)-(x>0)]+=1
    st=np.zeros(2*n+3,np.int64); st[1:]=np.cumsum(cnt); pos=st[:-1].copy(); occ=np.empty(len(L),np.int64)
    for c in range(N):
        for j in range(off[c],off[c+1]): i=2*abs(L[j])-(L[j]>0); occ[pos[i]]=c; pos[i]+=1
    units=[c for c in range(N) if off[c+1]-off[c]==1]
    for t in range(first,N):
        val=np.zeros(n+1,np.int64); q=[0]; q.pop(); bad=False
        for j in range(off[t],off[t+1]):
            x=-L[j]
            if val[abs(x)]==0: val[abs(x)]=1 if x>0 else -1; q.append(x)
        for c in units:
            if c<t:
                x=L[off[c]]; s=1 if x>0 else -1
                if val[abs(x)]==0: val[abs(x)]=s; q.append(x)
                elif val[abs(x)]!=s: bad=True
        h=0
        while h<len(q) and not bad:
            x=-q[h]; h+=1; i=2*abs(x)-(x>0)
            for z in range(st[i],st[i+1]):
                c=occ[z]
                if c>=t: continue
                free=0;last=0;sat=False
                for j in range(off[c],off[c+1]):
                    y=L[j]; v=val[abs(y)]
                    if v==0: free+=1;last=y
                    elif (v>0)==(y>0): sat=True;break
                if sat: continue
                if free==0: bad=True;break
                if free==1: val[abs(last)]=1 if last>0 else -1; q.append(last)
        if not bad: return t
    return -1
r=run(off,L,n,len(C)); assert P[-1]==[],'the last clause is not empty'
print('proof steps',len(P),'last clause empty',P[-1]==[],'all steps follow by unit propagation' if r<0 else f'FAILED at {r-len(C)}')
