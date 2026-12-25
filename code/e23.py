"""E23: certified share when every relation has its own scale: link-by-link dominance (exact by Proposition 1b), queries with two different relations"""
"""E14: settling one query by path comparisons. Each answer 'path P is at least as strong as path Q' is a linear constraint on the scale,
so ScaleCert can be rerun on the scales that remain. Hidden truth: a t-norm from the Aczel-Alsina, Dombi or Yager family with random exponent."""
import sys,json,time
from fkg import *
n_=sys.argv[1]; NQ=int(sys.argv[2]); seed=int(sys.argv[3]); rng=np.random.default_rng(seed); x=load(n_); k=10; BUD=[0,2,5,10,20]; NC=int(sys.argv[4]) if len(sys.argv)>4 else 120; PILOT=len(sys.argv)>5; PRE='e18'; PILOT=False
if n_=='ppi5k': x=pd.concat([x,x.rename(columns=dict(h='t',t='h'))]).groupby(['h','r','t'],as_index=False).w.max()
G=FKG(x); rin=collections.defaultdict(list)
for h,r in G.out: rin[h].append(r)
inc=collections.defaultdict(list)
for h,r,t in zip(x.h.values,x.r.values,x.t.values): inc[t].append((h,r))
lastq=None
def query(tp):
    global lastq
    t0=time.time()
    while time.time()-t0<25:
        i=rng.integers(len(x)); h,r,t=x.h.values[i],x.r.values[i],x.t.values[i]
        if len(G.out[(h,r)][0])>200: continue
        if tp=='2i':
            c=inc[t]
            if len(c)<2: continue
            a,b=rng.choice(len(c),2,False); q=[(c[a][0],[c[a][1]]),(c[b][0],[c[b][1]])]
        else:
            if t not in rin: continue
            rs=[r,rng.choice(rin[t])]
            if tp=='3p':
                m=rng.choice(G.out[(t,rs[1])][0])
                if m not in rin or len(G.out[(h,r)][0])*len(G.out[(t,rs[1])][0])>2000: continue
                rs.append(rng.choice(rin[m]))
            q=[(h,rs)]
        lastq=q; A=answers(G,q)
        if 20<=len(A)<=200: return A
def pos(q):      # proofs as (level of relation 1, level of relation 2), two different relations
    rl=[r for b in q for r in b[1]]
    if len(rl)!=2 or rl[0]==rl[1]: return None
    P=collections.defaultdict(set)
    if len(q)==1:
        for m,l in zip(*G.out[(q[0][0],rl[0])]):
            e=G.out.get((m,rl[1]))
            if e is not None:
                for t,l2 in zip(*e):
                    if t!=q[0][0]: P[t].add((l,l2))
    else:
        a,b=(dict(zip(*G.out[(h,r[0])])) for h,r in q)
        for t in a.keys()&b.keys():
            if t not in(q[0][0],q[1][0]): P[t].add((a[t],b[t]))
    return [np.array(sorted(P[t])) for t in sorted(P)]

R=[]; t0=time.time()
for tp in('2p','2i'):
    got=0; t0=time.time()
    while got<100 and time.time()-t0<50:
        A=query(tp)
        if A is None: continue
        P=pos(lastq)
        if P is None: continue
        got+=1; ts,V,off=pack(A); c=cost(G.u0,V,off); rows=np.flatnonzero((c[None]<c[:,None]-1e-9).sum(1)<k)
        dm=lambda X,Y:all((X>=y).all(1).any() for y in Y); S=[np.sort(z,1) for z in P]; o=[]
        for Z in(S,P):
            ce=st=0
            for a in rows:
                nb=ns=0
                for b in range(len(P)):
                    if a==b: continue
                    f=dm(Z[a],Z[b]); nb+=not f; ns+=(not f) or dm(Z[b],Z[a])
                    if nb>=k: break
                ce+=nb<k; st+=nb<k and ns<k
            o+=[ce/len(rows),st/len(rows)]
        R.append(dict(ds=n_,tp=tp,one=o[0],one_s=o[1],sep=o[2],sep_s=o[3]))
json.dump(R,open(f'../results/e23_{n_}.json','w')); d=pd.DataFrame(R); print(n_); print(d.groupby('tp')[['one','one_s','sep','sep_s']].agg('mean').round(3),d.groupby('tp').size())
