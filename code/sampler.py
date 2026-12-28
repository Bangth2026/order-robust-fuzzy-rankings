"""Sampling of queries with limits on the number of draws only, so that results do not depend on the speed of the machine."""
from fkg import *
import fkg
class Big(Exception): pass
LIM=400000   # largest number of partial proofs in one step of the expansion
def reach(G,h,rels):
    cur={h:np.zeros((1,0),int)}
    for r in rels:
        nxt=collections.defaultdict(list); c=0
        for m,P in cur.items():
            e=G.out.get((m,r))
            if e is None: continue
            c+=len(P)*len(e[0])
            if c>LIM: raise Big
            for t,l in zip(*e): nxt[t].append(np.hstack([P,np.full((len(P),1),l)]))
        cur={}
        for t,L in nxt.items():
            V=np.unique(np.sort(np.vstack(L),1),axis=0); cur[t]=V[pareto(V)] if len(V)>1 else V
    return cur
fkg.reach=reach
def graph(n):
    x=load(n)
    if n=='ppi5k': x=pd.concat([x,x.rename(columns=dict(h='t',t='h'))]).groupby(['h','r','t'],as_index=False).w.max()
    return x,FKG(x)
class Sampler:
    """draw(tp) is steps 1 to 4 of the procedure in Supplement S1; same random draws as e1c.py for the same generator.
    kept(tp,n,...) yields up to n queries with lo..hi answers and at most `ties` answers in the first k ranks, within `draws` draws.
    first: drop a query whose first link has more than this many ends; prod: for 3p, largest product of the fan-outs of the first two links."""
    def __init__(s,n,rng):
        s.n=n; s.x,s.G=graph(n); s.rng=rng; s.rin=collections.defaultdict(set); s.inc=collections.defaultdict(list); s.log=[]
        for h,r in s.G.out: s.rin[h].add(r)
        for h,r,t in zip(s.x.h.values,s.x.r.values,s.x.t.values): s.inc[t].append((h,r))
    def draw(s,tp):
        rng,G,x=s.rng,s.G,s.x; i=rng.integers(len(x)); h,r,t=x.h.values[i],x.r.values[i],x.t.values[i]; s.fan=[len(G.out[(h,r)][0])]
        if tp in('2p','3p'):
            rs=[r]
            for _ in range(int(tp[0])-1):
                if t not in s.rin: return None
                r=rng.choice(sorted(s.rin[t])); ts=G.out[(t,r)][0]; t=rng.choice(ts); rs.append(r); s.fan.append(len(ts))
            return [(h,rs)]
        if tp=='2i':
            c=s.inc[t]
            if len(c)<2: return None
            a,b=rng.choice(len(c),2,False); return [(c[a][0],[c[a][1]]),(c[b][0],[c[b][1]])]
        if t not in s.rin: return None
        r2=rng.choice(sorted(s.rin[t])); z=rng.choice(G.out[(t,r2)][0]); c=[e for e in s.inc[z] if e!=(t,r2)]
        if not c: return None
        b=c[rng.integers(len(c))]; return [(h,[r,r2]),(b[0],[b[1]])]
    def kept(s,tp,n,lo=20,hi=1500,ties=60,draws=20000,k=10,first=None,prod=None,ok=None):
        c=collections.Counter(tp=tp)
        s.log.append(c)
        while c['kept']<n and c['draws']<draws:
            c['draws']+=1; q=s.draw(tp)
            if q is None: c['none']+=1; continue
            if first and s.fan[0]>first: c['first']+=1; continue
            if prod and tp=='3p' and s.fan[0]*s.fan[1]>prod: c['prod']+=1; continue
            if ok and not ok(q): c['other']+=1; continue
            try: A=answers(s.G,q)
            except Big: c['big']+=1; continue
            if len(A)<lo: c['few']+=1; continue
            if len(A)>hi: c['many']+=1; continue
            ts,V,off=pack(A); c0=cost(s.G.u0,V,off); rows=np.flatnonzero((c0[None]<c0[:,None]-tol(s.n)).sum(1)<k)
            if ties and len(rows)>ties: c['ties']+=1; continue
            c['kept']+=1; yield q,A,ts,V,off,c0,rows
def pos(G,q):      # proofs as (level of relation 1, level of relation 2) for two links with two different relations
    rl=[r for b in q for r in b[1]]; P=collections.defaultdict(set)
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
def two(q): rl=[r for b in q for r in b[1]]; return len(rl)==2 and rl[0]!=rl[1]
