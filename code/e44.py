"""E44: further samples of one row of Table 4, drawn with the same procedure, to see how far five samples can be off (Supplement S1, text after Table S1l).
usage: e44.py graph shape queries first_seed last_seed     writes ../results/e44_graph_shape.json"""
import sys,json; from sampler import *
n,tp,NQ,a,b=sys.argv[1],sys.argv[2],int(sys.argv[3]),int(sys.argv[4]),int(sys.argv[5]); out=[]
for seed in range(a,b+1):
    rng=np.random.default_rng(seed); s=Sampler(n,rng); U=scales(s.G.K,s.G.u0,None,200,rng); c=[]
    for q,A,ts,V,off,c0,rows in s.kept(tp,NQ): o,_,mix=cert_query(s.G,A,10,None,U,rows)[4:]; assert mix==0; c.append(float(((o!=1).sum(1)<10).mean()))
    out.append(dict(ds=n,tp=tp,seed=seed,queries=len(c),cert=float(np.mean(c)))); print(out[-1],flush=True)
json.dump(out,open(f'../results/e44_{n}_{tp}.json','w'),indent=1)
