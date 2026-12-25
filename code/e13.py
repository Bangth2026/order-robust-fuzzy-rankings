"""E13: list length k, ties, longer chains, share of comparisons that need the LP, run time."""
import sys,json,time
from fkg import *
n=sys.argv[1]; rng=np.random.default_rng(21); x=load(n)
if n=='ppi5k': x=pd.concat([x,x.rename(columns=dict(h='t',t='h'))]).groupby(['h','r','t'],as_index=False).w.max()
G=FKG(x);rin=collections.defaultdict(list)
for h,r in G.out: rin[h].append(r)
U=scales(G.K,G.u0,None,100,rng); res=[]
def q(m):
    i=rng.integers(len(x)); h,r,t=x.h.values[i],x.r.values[i],x.t.values[i]; rs=[r]
    for _ in range(m-1):
        if t not in rin: return None
        r=rin[t][rng.integers(len(rin[t]))]; t=rng.choice(G.out[(t,r)][0]); rs.append(r)
    return [(h,rs)]
for m,NQ,B in((2,60,40),(4,30,60)):
    got=0;t0=time.time()
    while got<NQ and time.time()-t0<B:
        z=q(m)
        if z is None: continue
        # skip explosive expansions early
        if len(G.out[(z[0][0],z[0][1][0])][0])>(300 if m==2 else 25): continue
        t1=time.time();A=answers(G,z);tA=time.time()-t1
        if not 20<=len(A)<=800: continue
        ts,V,off=pack(A);s=cost(G.u0,V,off)
        r=dict(ds=n,m=m,n=len(A),proofs=len(V),t_answer=tA)
        for k in(1,5,10,20):
            rows=np.flatnonzero((s[None]<s[:,None]-1e-9).sum(1)<k)
            if len(rows)>80: continue
            t1=time.time();_,_,_,S,out,nlp,mix=cert_query(G,A,k,None,U,rows);dt=time.time()-t1
            c=(out!=1).sum(1)<k; r[f'cert{k}']=float(c.mean());r[f'rep{k}']=len(rows)
            if k==10: 
                # without the LP: count LP-certified pairs as uncertified
                r.update(t_cert=dt,nlp=nlp,mix=mix,pairs=len(rows)*(len(A)-1))
        res.append(r);got+=1
json.dump(res,open(f'../results/e13_{n}.json','w')); d=pd.DataFrame(res); print(n);print(d.groupby('m')[[c for c in d if c not in('ds','m')]].mean().round(3).T); print(d.groupby('m').size())
