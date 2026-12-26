import pandas as pd,numpy as np,pickle,collections
D='../data/'; F=dict(MEN='EN-MEN-TR-3k',SimLex='EN-SIMLEX-999',SimVerb='EN-SimVerb-3500',WS353='EN-WS-353-ALL',MTurk771='EN-MTurk-771',RW='EN-RW-STANFORD')
B={n:[(a[0].lower(),a[1].lower(),float(a[-1])) for a in(l.split() for l in open(D+'ws/'+f)) if len(a)>=3] for n,f in F.items()}
B['HyperLex']=[(a[0].lower(),a[1].lower(),float(a[5])) for a in(l.split() for l in open(D+'ws/hl/hyperlex-all.txt').readlines()[1:])]
W={w for b in B.values() for a in b for w in a[:2]}
x=pd.read_csv(D+'cn_en.tsv',sep='\t',header=None,names=['r','h','t','w','s'],quoting=3,keep_default_na=False); x=x[x.h!=x.t]; x['r']=x.r.str[3:]
R,_=pickle.load(open('../results/human.pkl','rb')); ri={r:i for i,r in enumerate(R)}; x=x[x.r.isin(R)&(x.h.isin(W)|x.t.isin(W))]; nr=len(R)
def cut(p):
    g=collections.defaultdict(list)
    for r1,w1,r2,w2 in p: g[(r1,r2)].append((min(w1,3.),min(w2,3.)))
    o=[]
    for (r1,r2),v in g.items():
        m=-1
        for w1,w2 in sorted(set(v),reverse=True):
            if w2>m: o.append((r1,w1,r2,w2)); m=w2
    return o
for v,z in dict(full=x,nowordnet=x[x.s!='/d/wordnet/3.1'],crowd=x[x.s.isin(['/d/conceptnet/4/en','/d/verbosity'])]).items():
    z=z.groupby(['r','h','t'],as_index=False).w.max(); adj=collections.defaultdict(dict)
    for r,h,t,w in zip(z.r.map(ri),z.h,z.t,z.w):
        for a,b,rr in((h,t,r),(t,h,r+nr)):
            if a in W: q=adj[a].setdefault(b,{}); q[rr]=max(w,q.get(rr,0))
    out={};od={}
    for n,b in B.items():
        P=[];Q=[]
        for a,c,y in b:
            A,C=adj.get(a,{}),adj.get(c,{}); d=[(r,w,-1,0) for r,w in A.get(c,{}).items()]; pr=[]
            for m in A.keys()&C.keys():
                if m in(a,c): continue
                for r1,w1 in A[m].items():
                    for r2,w2 in C[m].items(): pr.append((r1,w1,(r2+nr)%(2*nr),w2))
            P.append((cut(d+pr),len(set(d+pr)))); Q.append((cut(pr),len(set(pr))))
        out[n]=[(a,c,y,*p) for (a,c,y),p in zip(b,P)]; od[n]=[(a,c,y,*p) for (a,c,y),p in zip(b,Q)]
        print(v,n,len(b),round(np.mean([p[1]>0 for p in P]),3),round(np.mean([p[1]>0 for p in Q]),3),flush=True)
    pickle.dump(out,open(f'../results/h_{v}.pkl','wb'))
    if v=='nowordnet': pickle.dump(od,open('../results/h_nowordnet_nodirect.pkl','wb'))
