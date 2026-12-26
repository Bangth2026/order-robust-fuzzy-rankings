"""E30: ScaleAsk when each of two relations has its own hidden scale (not part of the paper since version V6). Replaces the last part of e18.py, which stopped by the clock.
usage: e30.py graph queries_per_shape"""
import sys,json; n_,NQ=sys.argv[1],int(sys.argv[2]); from sampler import *
src=open('e18.py').read(); BUD=[0,2,5,10,20]; k=10; NC=120
exec(src[src.index('def cumcount'):src.index("f=dict(aa=")])          # Cone, robust, run: the procedure itself, unchanged
s=Sampler(n_,np.random.default_rng(30)); G=s.G; rng=np.random.default_rng(31); R=[]; q_=0
f=dict(aa=lambda d,p:(-np.log(d))**p,dombi=lambda d,p:((1-d)/d)**p,yager=lambda d,p:(1-d)**p); lev=lambda V:(lambda L:L[L<G.K-1])(np.unique(V)); d_=lambda U,L:np.array([-np.diff(np.append(u[L],0)) for u in U])
for tp in('2p','2i'):
    for q,A,*_ in s.kept(tp,NQ,hi=200,ties=None,first=200,ok=two):
        P=pos(G,q); fam=(list(f)+['steps'])[q_%4]; q_+=1; V=np.vstack(P); Ls=[lev(V[:,j]) for j in(0,1)]
        if min(map(len,Ls))==0: s.log[-1]['one_level']+=1; continue
        hs=[f[fam](np.clip(G.lv,1e-9,1),float(np.exp(rng.normal(0,.7)))) if fam!='steps' else scales(G.K,G.u0,None,4,rng)[rng.integers(4)] for _ in range(2)]
        g=np.random.default_rng(5000+q_); off=np.cumsum([0]+[len(z) for z in P]); pt=sum((hs[j]/hs[j].max())[V[:,j]] for j in(0,1)); pn=G.u0[V].sum(1); nom=np.minimum.reduceat(pn,off[:-1])
        U1,U2=scales(G.K,G.u0,None,200,g),scales(G.K,G.u0,None,200,g)[g.permutation(200)]; w=g.random(200)[:,None]; L=lev(V)
        arr={'one':(cumcount(V,L),off,pt,nom,pn,d_(U1,L)),'sep':(np.hstack([cumcount(V[:,[j]],Ls[j]) for j in(0,1)]),off,pt,nom,pn,np.hstack([w*d_(U1,Ls[0]),(1-w)*d_(U2,Ls[1])]))}
        for key,ar in arr.items():
            o,dr=run(ar,None,'committee',0,np.random.default_rng(5000+q_)); R.append(dict(ds=n_,q=q_,tp=tp,fam=fam,mod=key,n=len(off)-1,drop=dr,o=o))
        json.dump(R,open(f'../results/e30_{n_}.json','w'))
json.dump([dict(ds=n_,**c) for c in s.log],open(f'../results/e30_rej_{n_}.json','w')); print(n_,[dict(c) for c in s.log])
