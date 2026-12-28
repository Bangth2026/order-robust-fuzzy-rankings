"""E42 (Section 6.3, Fig. 3, Tables S8e to S8g). Three additions to e38.py for chains and intersections of two links or for all shapes:
 sweep   degrees = logistic(tau*alpha*score + beta + delta), alpha and beta from the calibration; a grid of shifts delta and temperatures tau, for both predictors.
         The labels for all scales cannot change, since the order of the links does not; only convex generators are of interest
 seeds   the calibrated ComplEx, trained again with other seeds (lp_train.py ... seed), on the queries of e38.py; seed 0 repeats e38.py and adds the number of undominated proofs
 bench   ComplEx, or the model given, on the published test queries for FB15k-237 of Ren and Leskovec (2020), copy at huggingface.co/datasets/zihao-wang/complex-query-answering-dataset
usage: e42.py sweep name model shape queries | seeds name seed shape queries | bench folder map shape queries [model]     folder holds test-qaa.json, kgindex.json and the FB15k-237 names (names.txt)"""
import sys; from e38 import *
import e38
SETT=[(1,d) for d in(0,3,6,9,12)]+[(.5,0),(2,0)]                                  # (tau, delta)
def write(fn,it):
    with open(fn,'w') as f:
        for r in it: f.write(json.dumps(r)+'\n'); f.flush()
SMALL=('top','score','ones','zero','a','all_cert','all_strict','all_fall','cvx_cert','cvx_strict','cvx_fall','true','quality','named','drawn','margin','hard','fronts')
class Bench(Model):                                      # reciprocal relations are relations of their own in the published queries
    def __init__(s,name,model,cal):
        super().__init__(name,model,cal); M=len(s.r)//2
        for (h,r),T in list(s.train.items()):
            if r<M:
                for t in T: s.train[t,r+M].add(h); s.tr[r+M].append((t,h))
SH=dict(p2=('r1(s1,e1)&r2(e1,f)',(('s1','r1','r2'),)),p3=('r1(s1,e1)&r2(e1,e2)&r3(e2,f)',(('s1','r1','r2','r3'),)),i2=('r1(s1,f)&r2(s2,f)',(('s1','r1'),('s2','r2'))),pi=('r1(s1,e1)&r2(e1,f)&r3(s2,f)',(('s1','r1','r2'),('s2','r3'))))
def published(folder,P,tp,n,skip):
    K=json.load(open(folder+'/kgindex.json')); z=[l.rstrip('\n').split('\t') for l in open(folder+'/names.txt')]; E=[x[1] for x in z if x[0]=='e']; R=[x[1] for x in z if x[0]=='r']; assert len(E)==P.N
    e={K['e'][x]:i for i,x in enumerate(E)}; r={K['r'][s+x]:i+j*len(R) for i,x in enumerate(R) for j,s in enumerate('+-')}
    w=set(); [w.add((K['e'][E[h]],K['r']['+'+R[q]],K['e'][E[t]])) for (h,q),T in P.train.items() if q<len(R) for t in T]
    v={tuple(map(int,l.split())) for l in open(folder+'/train_kg.tsv')}; print('training links',len(w),'found in the published graph',len(w&v),flush=True); assert w<=v or len(w-v)<30
    f,br=SH[tp]; Q=json.load(open(folder+'/test-qaa.json'))[f]; o=np.random.default_rng([42,len(tp),ord(tp[0])]).permutation(len(Q))[skip:skip+n]
    X=[([(e[Q[i][0][b[0]]],[r[Q[i][0][x]] for x in b[1:]]) for b in br],{e[x] for x in Q[i][1].get('f',[])},{e[x] for x in Q[i][2]['f']},int(i)) for i in o]; return sorted(X,key=lambda x:x[0][0][1])
if __name__=='__main__':
    how=sys.argv[1]; t0=time.time()
    if how=='sweep':
        name,model,tp,n=sys.argv[2:5]+[int(sys.argv[5])]; P=prepare(Model(name,model,'platt')); al,be=P.ab; Qs=queries(P,n,tp); print(name,model,al,be,flush=True)
        def it():
            for tau,d in SETT:
                P.ab=np.array([al*tau,be+d]); P.memo.clear()
                for q in Qs:
                    r=label(P,q,tp,drawn=False); yield dict(ds=name,model=model,tp=NM[tp],tau=tau,delta=d,q=str(q),**{k:v for k,v in r.items() if k in SMALL and k not in('quality','margin','true')})
                print(name,model,tp,tau,d,round(time.time()-t0),flush=True)
        write(f'../results/e42_sweep_{name}_{model}_{NM[tp]}.jsonl',it())
    if how=='seeds':
        name,seed,tp,n=sys.argv[2:5]+[int(sys.argv[5])]; P=prepare(Model(name,'complex','sigmoid')); Qs=queries(P,n,tp); z=np.load(f'../data/lp/{name}_s{seed}.npz' if seed!='0' else f'../data/lp/{name}.npz'); P.e,P.r=z['e'],z['r']; P.cal='platt'; P.ab=P.fit(); print(name,seed,P.ab,flush=True)
        write(f'../results/e42_seed{seed}_{name}_{NM[tp]}.jsonl',(dict(ds=name,seed=int(seed),tp=NM[tp],q=str(q),**{k:v for k,v in label(P,q,tp).items() if k in SMALL}) for q in Qs)); print(name,seed,tp,round(time.time()-t0))
    if how=='bench':
        folder,cal,tp,n=sys.argv[2:5]+[int(sys.argv[5])]; model=sys.argv[6] if len(sys.argv)>6 else 'complex'; P=prepare(Bench('fb15k237',model,cal)); X=published(folder,P,tp,n,0)
        def it():
            for q,easy,hard,i in X:                      # answers and hard answers are those of the published files
                e38.truth=lambda P,q: easy|hard
                e38.reached=lambda d,q: easy
                r=label(P,q,tp); yield dict(cal=cal,model=model,tp=NM[tp],i=i,q=str(q),known=len(easy),**{k:v for k,v in r.items() if k in SMALL})
        write(f'../results/e42_bench_{model+"_" if model!="complex" else ""}{cal}_{NM[tp]}.jsonl',it()); print('bench',model,cal,tp,round(time.time()-t0))
