import pickle,collections,numpy as np
R,D=pickle.load(open('../results/human.pkl','rb')); nR=2*len(R)
W=lambda w:.1+.9*(np.log(np.clip(w,.1,3))-np.log(.1))/(np.log(3)-np.log(.1))
def prune(p):
    g=collections.defaultdict(list)
    for r1,w1,r2,w2 in p: g[(r1,r2)].append((min(w1,3),min(w2,3)))
    o=[]
    for (r1,r2),v in g.items():
        m=-1
        for w1,w2 in sorted(set(v),reverse=True):
            if w2>m: o.append((r1,w1,r2,w2)); m=w2
    return o
def words(n):
    B='../data/ws/'; f=dict(MEN='EN-MEN-TR-3k',SimLex='EN-SIMLEX-999',SimVerb='EN-SimVerb-3500',WS353='EN-WS-353-ALL',MTurk771='EN-MTurk-771',RW='EN-RW-STANFORD',HyperLex='hl/hyperlex-all.txt')[n]
    L=[l.split() for l in open(B+f)]; L=L[1:] if n=='HyperLex' else L
    return [tuple(sorted((a[0].lower(),a[1].lower()))) for a in L if len(a)>=3]
def build(n):
    P,y=D[n];k=words(n);use=[i for i,p in enumerate(P) if p];y=np.array(y)[use];k=[k[i] for i in use];P=[prune(P[i]) for i in use]
    off=np.cumsum([0]+[len(p) for p in P]);A=np.array([q for p in P for q in p],float);two=A[:,2]>=0
    a=W(A[:,1]);b=np.where(two,W(np.where(two,A[:,3],3)),1.);i=np.arange(len(a));r1=A[:,0].astype(int);r2=A[:,2].astype(int)
    F=np.zeros((len(a),2*nR));np.add.at(F,(i,r1),1);np.add.at(F,(i[two],r2[two]),1);np.add.at(F,(i,nR+r1),-np.log(a));np.add.at(F,(i[two],nR+r2[two]),-np.log(b[two]))
    return F,off,y,k
