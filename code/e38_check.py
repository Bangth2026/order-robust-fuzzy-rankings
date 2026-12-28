"""Compares the labels of e38.py with those of e36.py, which bounds every last link without dropping a proof.
usage: e38_check.py stored          compares the stored results of both programs (needs no trained vectors)
       e38_check.py [queries]       labels the queries of e36.py again, all if the number is left out"""
import sys,json,ast,glob
if sys.argv[1:]==['stored']:
    E={}; tot=bad=0
    for g in('fb15k237','codexm'):
        for l in open(f'../results/e36_{g}.jsonl'): x=json.loads(l); E[g,x['cal'],x['tp'],x['q']]=x
    for f in sorted(glob.glob('../results/e38_*_complex_*.jsonl')):
        for r in map(json.loads,open(f)):
            x=E.get((r['ds'],r['cal'],r['tp'],r['q']))
            if not x or 'a' not in r: continue
            assert sorted(r['a'])==sorted(x['a']); D={a:i for i,a in enumerate(r['a'])}
            for k in('all_cert','all_strict','cvx_cert','cvx_strict'):
                for a,v in zip(x['a'],x[k]): tot+=1; bad+=r[k][D[a]]!=v
    print('labels compared',tot,'different',bad); sys.exit(bad>0 or tot==0)
from e38 import *
n=int(sys.argv[1]) if len(sys.argv)>1 else 10**9; bad=0; tot=0; t0=time.time(); NI={v:k for k,v in NM.items()}
for name in('codexm','fb15k237'):
    X=[json.loads(l) for l in open(f'../results/e36_{name}.jsonl')]
    for cal in('sigmoid','softmax'):
        P=prepare(Model(name,'complex',cal))
        for tp in('2i','2p','pi','3p'):
            Y=[x for x in X if x['cal']==cal and x['tp']==tp][:n]
            for x in Y:
                t1=time.time(); r=label(P,ast.literal_eval(x['q']),NI[tp]); D=dict(zip(r['a'],range(len(r['a'])))); assert sorted(r['a'])==sorted(x['a']),(name,cal,tp,x['q'])
                for f in('all_cert','all_strict','cvx_cert','cvx_strict','true'):
                    for a,v in zip(x['a'],x[f]): tot+=1; b=r[f][D[a]]!=v; bad+=b; b and print(name,cal,tp,x['q'],a,f,'e36',v,'e38',r[f][D[a]])
                if len(Y)<6: print(name,cal,tp,'proofs',r['proofs'],'answers',r['cand'],'cert',np.mean(r['all_cert']).round(2),np.mean(r['cvx_cert']).round(2),'named',np.mean(r['named']).round(2),np.mean(r['named_uncut']).round(2),'drawn',np.mean(np.array(r['drawn'])<.95).round(2),'fall',np.mean(r['all_fall']).round(2),np.mean(r['cvx_fall']).round(2),round(time.time()-t1,1),'was',x['sec'],flush=True)
print('labels',tot,'different',bad,round(time.time()-t0))
