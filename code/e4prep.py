import pandas as pd,numpy as np,pickle,collections
D='../data/'
B={}
for n,f in dict(MEN='EN-MEN-TR-3k',SimLex='EN-SIMLEX-999',SimVerb='EN-SimVerb-3500',WS353='EN-WS-353-ALL',MTurk771='EN-MTurk-771',RW='EN-RW-STANFORD').items():
    B[n]=[(a[0].lower(),a[1].lower(),float(a[-1])) for a in(l.split() for l in open(D+'ws/'+f)) if len(a)>=3]
B['HyperLex']=[(a[0].lower(),a[1].lower(),float(a[5])) for a in(l.split() for l in open(D+'ws/hl/hyperlex-all.txt').readlines()[1:])]
W={w for b in B.values() for a in b for w in a[:2]}; print(len(W))
x=pd.read_csv(D+'cn_en.tsv',sep='\t',header=None,names=['r','h','t','w','s'],quoting=3,keep_default_na=False)
x=x[x.h!=x.t]; x['r']=x.r.str[3:]
keep=x.r.value_counts(); keep=[r for r in keep.index if keep[r]>=5000 and r!='ExternalURL']; x=x[x.r.isin(keep)]
x=x.groupby(['r','h','t'],as_index=False).w.max(); print(len(x),x.w.describe())
R=sorted(keep); ri={r:i for i,r in enumerate(R)}; print(R)
adj=collections.defaultdict(dict)
nod=x[(x.h.isin(W))|(x.t.isin(W))]
for r,h,t,w in zip(nod.r.map(ri),nod.h,nod.t,nod.w):
    for a,b,rr in((h,t,r),(t,h,r+len(R))):
        if a in W: adj[a].setdefault(b,{}); adj[a][b][rr]=max(w,adj[a][b].get(rr,0))
out={}
for n,b in B.items():
    P=[]
    for a,c,y in b:
        A,C=adj.get(a,{}),adj.get(c,{}); pr=[]
        for r,w in A.get(c,{}).items(): pr.append((r,w,-1,0))
        for m in (A.keys()&C.keys() if len(A)<len(C) else C.keys()&A.keys()):
            if m in(a,c): continue
            for r1,w1 in A[m].items():
                for r2,w2 in C[m].items(): pr.append((r1,w1,(r2+len(R))%(2*len(R)),w2))
        P.append(sorted(set(pr)))
    out[n]=(P,[y for *_,y in b]); print(n,len(b),'covered',np.mean([len(p)>0 for p in P]),'direct',np.mean([any(q[2]<0 for q in p) for p in P]),'med',np.median([len(p) for p in P]))
pickle.dump((R,out),open('../results/human.pkl','wb'))
