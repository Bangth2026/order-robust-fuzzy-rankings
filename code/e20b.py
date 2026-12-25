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
"""E20: degrees themselves are noisy: every link moves by up to e; do reported answers stay in the product top 10?"""
QS=[];q=0
while q<NQ and time.time()-TL<60:
    tp=('2p','2i','3p')[q%3]; q+=1
    if n_=='junyi' and tp=='2i': tp='2p'
    A=query(tp)
    if A is None: continue
    ts,V,off=pack(A); c0=cost(G.u0,V,off); rows=np.flatnonzero((c0[None]<c0[:,None]-1e-9).sum(1)<k)
    if len(rows)>40: continue
    cert=(cert_query(G,A,k,None,W0,rows)[4]!=1).sum(1)<k; srt=np.sort(c0); oth=np.array([(np.abs(c0-c0[a])<=1e-9).sum()-1+(c0<c0[a]-1e-9).sum()>=k for a in rows]); QS.append((lastq,[ts[a] for a in rows],cert,srt[min(k,len(srt)-1)]-c0[rows],oth))
res=[]
for e_ in(.01,.05,.1):
    st=[[] for _ in QS]
    for d in range(6):
        y=x.copy(); y['w']=np.clip(y.w+np.random.default_rng(d).uniform(-e_,e_,len(y)),1e-3,1); H=FKG(y)
        for i,(qq,tt,*_) in enumerate(QS):
            B=_ans(H,qq); t2,V,off=pack(B); c=cost(H.u0,V,off); ix={t:j for j,t in enumerate(t2)}; st[i].append([(c<c[ix[t]]-1e-12).sum()<k for t in tt])
    for i,(qq,tt,ce,mg,bt) in enumerate(QS):
        for s_,c_,m_,b_ in zip(np.mean(st[i],0),ce,mg,bt): res.append(dict(ds=n_,q=i,e=e_,stay=float(s_),cert=bool(c_),tie=bool(b_),margin=float(m_),w=1/len(tt)))
json.dump(res,open(f'../results/e20b_{n_}.json','w')); d=pd.DataFrame(res); print(n_,len(QS),round(time.time()-TL)); print(d.groupby(['tie','e','cert']).apply(lambda z:np.average(z.stay,weights=z.w),include_groups=False).unstack().round(3).to_string())
