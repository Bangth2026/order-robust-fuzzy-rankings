"""E45 (Section 6.2, Table S1n). The certificate against random scales: how many of the top-10 answers that survive S random scales are not certified, for S = 10, 50, 200, 1000.
An answer survives if no scale of the sample puts ten or more answers strictly above it. By Table 4 of the paper every answer without a certificate falls under some scale,
so an answer that survives without a certificate is an error of the sample. The scales are those of fkg.scales; the first 200 are the ones used by e33.py.
usage: e45.py graph seed                          recorded links, the queries of e1cq_graph_seed.jsonl, with the time of both tests after the proofs have been collected
       e45.py lp name model map shape queries     links of a predictor, the queries of e38.py; shapes 2i and 2p only, where the labels are exact (Proposition 1)
writes ../results/e45_*.jsonl: one line per query with the number of listed answers, of certified ones and of survivors for each S"""
import sys,json,time,numpy as np
SS=(10,50,200,1000); k=10
def survivors(ranks):                       # ranks: for each scale the number of answers strictly above each listed answer
    return [ranks[:s].max(0)<k for s in SS]
def above(U,V,off,rows):                         # as beaten() of e33.py, scale by scale
    o=np.zeros((len(U),len(rows)),int)
    for i,u in enumerate(U):
        c=np.minimum.reduceat(u[V].sum(1),off[:-1]); s=np.sort(c); o[i]=np.searchsorted(s,c[rows]-1e-9*np.maximum(1e-3,c[rows]),side='left')
    return o
if __name__=='__main__' and sys.argv[1]!='lp':
    from e33 import *
    n,seed=sys.argv[1],int(sys.argv[2]); x,G=graph(n); TOL=tol(n); lv=G.lv; U=scales(G.K,G.u0,None,SS[-1],np.random.default_rng(1000+seed)); out=open(f'../results/e45_{n}_{seed}.jsonl','w'); t=lambda: time.perf_counter()
    covers(np.zeros((1,2)),np.array([0,1]),np.array([0]),np.array([0]),TOL)
    for line in open(f'../results/e1cq_{n}_{seed}.jsonl'):
        z=json.loads(line); A=answers(G,eval(z['q'])); ts,V,off=pack(A); al=np.arange(len(ts)); base=cost(G.u0,V,off); rows=np.flatnonzero((base[None]<base[:,None]-TOL).sum(1)<k); assert len(ts)==z['n'] and len(rows)==z['top']
        t0=t(); cert=(~covers(V.astype(float),off,rows,al,TOL)).sum(1)<k; t1=t(); r=above(U[:200],V,off,rows); t2=t(); r=np.vstack([r,above(U[200:],V,off,rows)]); S=survivors(r); assert all(s[cert].all() for s in S)
        out.write(json.dumps(dict(ds=n,tp=z['tp'],q=z['q'],top=len(rows),cert=int(cert.sum()),surv=[int(s.sum()) for s in S],t_cert=t1-t0,t_200=t2-t1))+'\n')
elif __name__=='__main__':
    from e38 import *
    from fkg import scales
    name,model,cal,tp,n=sys.argv[2:6]+[int(sys.argv[6])]; P=prepare(Model(name,model,cal)); rng=np.random.default_rng(45); assert tp in('p2','i2')
    with open(f'../results/e45_lp_{name}_{model}_{cal}_{NM[tp]}.jsonl','w') as out:
        for q in queries(P,n,tp):
            rec,Q,V,O,rows,ix,_,_=label(P,q,tp,drawn=False,full=True); lv=np.unique(V)[::-1]; W=len(lv)-1-np.searchsorted(lv[::-1],V); o=np.argsort(O,kind='stable'); W,O=W[o],O[o]; off=np.r_[np.searchsorted(O,np.arange(O.max()+1)),len(O)]
            U=scales(len(lv)+1,None,None,SS[-1],rng); S=survivors(above(U,W,off,ix)); c=np.array(rec['all_cert'],bool); assert all(s[c].all() for s in S)
            out.write(json.dumps(dict(ds=name,model=model,cal=cal,tp=NM[tp],q=str(q),top=len(rows),cert=int(c.sum()),surv=[int(s.sum()) for s in S]))+'\n'); out.flush()
