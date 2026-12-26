"""Section 6.3: product scores of the listed answers of the two-link chains of e36, and the part of the cost that comes from the weaker link of the best proof.
usage: e36_share.py name     writes ../results/e36_share_name.json"""
import sys,json,ast,numpy as np; from e36 import Predictor
name=sys.argv[1]; X=[x for x in map(json.loads,open(f'../results/e36_{name}.jsonl')) if x['tp']=='2p']; out={}
for cal in('sigmoid','softmax'):
    P=Predictor(name,cal); w=[]; v=[]
    for x in sorted((x for x in X if x['cal']==cal),key=lambda x:ast.literal_eval(x['q'])[0][1][1]):
        (h,(r,s)),=ast.literal_eval(x['q']); c=P.cost(np.array([h]),r)[:,0].astype(float); L=P.matrix(s)
        for t in x['a']: k=c+L[t]; i=np.argmin(k); w.append(max(c[i],L[t,i])/max(k[i],1e-300)); v.append(np.exp(-k[i]))
    out[cal]=dict(answers=len(w),score_quartiles=np.quantile(v,[.25,.5,.75]).tolist(),weaker_link_median=float(np.median(w)),above90=float(np.mean(np.array(w)>.9)))
json.dump(out,open(f'../results/e36_share_{name}.json','w'),indent=1); print(out,flush=True)
