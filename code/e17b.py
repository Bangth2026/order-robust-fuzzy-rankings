"""E17: (a) how fragile are top-10 answers under a prior on named t-norm families; (b) certification when only the order within each relation is trusted."""
src=open('e15.py').read(); import sys; exec(src[:src.index('def cumcount')].replace("PILOT=len(sys.argv)>5","PILOT=False"))
sys.argv=sys.argv; TL=time.time(); R=[]
f=dict(aa=lambda d,p:(-np.log(d))**p,dombi=lambda d,p:((1-d)/d)**p,yager=lambda d,p:(1-d)**p)
US=[]; g=np.random.default_rng(3)
for i in range(300): US.append(f[list(f)[i%3]](np.clip(G.lv,1e-9,1),float(np.exp(g.normal(0,.7)))))
US=np.array(US); W0=scales(G.K,G.u0,None,200,g); lastq=None
_ans=answers
def answers(G,q):
    global lastq; lastq=q; return _ans(G,q)
def lp2(PA,q,keys):   # separate non-increasing cost per relation, constant allowed; PA,q: count vectors over sorted (rel,level)
    m=len(keys); M=[np.append(q-p,1) for p in PA]
    for j in range(m-1):
        if keys[j][0]==keys[j+1][0]: z=np.zeros(m+1);z[j+1]=1;z[j]=-1;M.append(z)
    c=np.zeros(m+1);c[-1]=-1
    return -linprog(c,A_ub=np.array(M),b_ub=np.zeros(len(M)),bounds=[(0,1)]*m+[(None,None)],method='highs').fun<=1e-9
q=0
while q<NQ and time.time()-TL<230:
    tp=('2p','2i','3p')[q%3]; q+=1
    if n_=='junyi' and tp=='2i': tp='2p'
    A=query(tp)
    if A is None: continue
    qq=lastq; ts,V,off=pack(A); c0=cost(G.u0,V,off); rows=np.flatnonzero((c0[None]<c0[:,None]-1e-9).sum(1)<k)
    if len(rows)>40: continue
    out=cert_query(G,A,k,None,W0,rows)[4]; cert=(out!=1).sum(1)<k
    pr=np.mean([[(c<c[a]-1e-12*abs(c[a])).sum()<k for a in rows] for c in (np.minimum(cost(u,V,off),1.) if i%3==2 else cost(u,V,off) for i,u in enumerate(US))],0)
    W=G.lv[V]; red=lambda z:np.maximum.reduceat(z,off[:-1]); T=[red(W.min(1)),red(np.maximum(W.sum(1)-W.shape[1]+1,0)),red(1/(1+(1/W-1).sum(1))),red(np.maximum(1-np.sqrt(((1-W)**2).sum(1)),0)),red(-(1/W**2).sum(1)),red(np.log10(1+np.prod(10**W-1,1)/9**(W.shape[1]-1)))]
    st=np.all([[(s>s[a]+1e-9).sum()<k for a in rows] for s in T],0)
    un={}
    for e_ in(.005,.01,.02,.05):
        A_=np.maximum(W-e_,0);B_=np.where(W<1,np.minimum(W+e_,1),1.); nb=np.zeros(len(rows),int)
        for i_,a_ in enumerate(rows):
            PA=A_[off[a_]:off[a_+1]]; dm_=(PA[:,None]>=B_[None]-1e-12).all(2).any(0); nb[i_]=(~np.logical_and.reduceat(dm_,off[:-1])).sum()-(not dm_[off[a_]:off[a_+1]].all())
        un[f'un{e_}']=float((nb<k).mean())
    rec=dict(ds=n_,tp=tp,n=len(A),top=len(rows),cert=float(cert.mean()),stable=float(st.mean()),stable_cert=float((st&cert).mean()),pr=pr.tolist(),c=cert.tolist(),s=st.tolist(),**un)
    # per relation, two links with two different relations
    if tp in('2p','2i'):
        rl=[r for b in qq for r in b[1]]
        if rl[0]!=rl[1]:
            P=collections.defaultdict(set)
            if tp=='2p':
                e1=G.out[(qq[0][0],rl[0])]
                for m,l in zip(*e1):
                    e2=G.out.get((m,rl[1]))
                    if e2 is not None:
                        for t,l2 in zip(*e2): P[t].add((l,l2))
            else:
                a_,b_=(dict(zip(*G.out[(h,r[0])])) for h,r in qq)
                for t in a_.keys()&b_.keys(): P[t].add((a_[t],b_[t]))
            P=[np.array(sorted(P[t])) for t in ts]; dm=lambda X,y_:(X>=y_).all(1).any(); cd=cl=0; nl=0
            for a in rows:
                bd=0;bl=0
                for b in range(len(P)):
                    if b==a: continue
                    un=[y_ for y_ in P[b] if not dm(P[a],y_)]
                    if not un: continue
                    bd+=1
                    if bl>=k: continue
                    ok=len(P[a])>1
                    for y_ in un:
                        if not ok: break
                        keys=sorted({(j,l) for z in list(P[a])+[y_] for j,l in enumerate(z)}); ix={x_:i for i,x_ in enumerate(keys)}; vec=lambda z:np.bincount([ix[(j,l)] for j,l in enumerate(z)],minlength=len(keys)).astype(float)
                        nl+=1; ok=lp2([vec(z) for z in P[a]],vec(y_),keys)
                    bl+=not ok
                cd+=bd<k; cl+=bl<k
            rec.update(rel_dom=cd/len(rows),rel_lp=cl/len(rows),rel_nlp=nl)
    R.append(rec); json.dump(R,open(f'../results/e17b_{n_}.json','w'))
d=pd.DataFrame(R); print(n_,len(d),round(time.time()-TL)); print(d.groupby('tp')[['cert','stable','stable_cert']+[c for c in('un0.005','un0.01','un0.02','un0.05') if c in d]].mean().round(3)); 
p=np.concatenate(d.pr);c=np.concatenate(d.c).astype(bool);s=np.concatenate(d.s).astype(bool); print('uncert: P(stay)<.95',(p[~c]<.95).mean().round(3),'median',np.median(p[~c]).round(3),'| stable but p<.95',(p[s&~c]<.95).mean().round(3),'stable&uncert share',(s&~c).mean().round(3), 'all p<.95',(p<.95).mean().round(3))
