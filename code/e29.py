"""E29: do answers stay in the top 10 under seven named and 300 drawn t-norms (Section 6.2, Supplement S7). Queries as in Supplement S1.
Replaces e17b.py and e22.py, which stopped by the clock. usage: e29.py graph queries [spread]
spread: standard deviation of the logarithm of the exponents, 0.7 in the paper; other values are the check of this choice in Supplement S7 (results/e37_*)"""
import sys,json; from sampler import *
n,NQ=sys.argv[1],int(sys.argv[2]); s=Sampler(n,np.random.default_rng(29)); G=s.G; k=10; g=np.random.default_rng(3); SD=float(sys.argv[3]) if len(sys.argv)>3 else .7; O='e29_' if SD==.7 else f'e37_{SD}_'
f=[lambda d,p:(-np.log(d))**p,lambda d,p:((1-d)/d)**p,lambda d,p:(1-d)**p]
US=np.array([f[i%3](np.clip(G.lv,1e-9,1),float(np.exp(g.normal(0,SD)))) for i in range(300)]); W0=scales(G.K,G.u0,None,200,g); R=[]
for tp in('2p','3p','2i','pi'):
    for q,A,ts,V,off,c0,rows in s.kept(tp,NQ):
        cert=(cert_query(G,A,k,None,W0,rows)[4]!=1).sum(1)<k; pr=np.zeros(len(rows))
        for i,u in enumerate(US):
            c=cost(u,V,off); c=np.minimum(c,1.) if i%3==2 else c; pr+=(c[None]<c[rows][:,None]-1e-12*np.abs(c[rows][:,None])).sum(1)<k
        W=G.lv[V]; red=lambda z:np.maximum.reduceat(z,off[:-1]); m=W.shape[1]
        T=[red(W.min(1)),red(np.maximum(W.sum(1)-m+1,0)),red(1/(1+(1/W-1).sum(1))),red(np.maximum(1-np.sqrt(((1-W)**2).sum(1)),0)),red(-(1/W**2).sum(1)),red(np.log10(1+np.prod(10**W-1,1)/9**(m-1)))]
        st=np.all([(z[None]>z[rows][:,None]+1e-9).sum(1)<k for z in T],0); b=np.sort(c0)[k]
        R.append(dict(ds=n,tp=tp,n=len(A),top=len(rows),mg=((b-c0[rows])/b if b>0 else 0*c0[rows]).tolist(),pr=(pr/len(US)).tolist(),c=cert.tolist(),s=st.tolist()))
json.dump(R,open(f'../results/{O}{n}.json','w')); SD==.7 and json.dump([dict(ds=n,**c) for c in s.log],open(f'../results/e29_rej_{n}.json','w')); print(n,[dict(c) for c in s.log])
