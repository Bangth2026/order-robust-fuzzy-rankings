"""E34 (Table 3). Description of the five graphs as they are read by fkg.load: duplicates merged, no loops, no links of degree 0."""
import json
from fkg import *
r=[]
for n in('junyi','onet20k','cn15k','ppi5k','nl27k'):
    x=load(n); v=x.w.value_counts(normalize=True)
    r.append(dict(ds=n,ent=len(set(x.h)|set(x.t)),rel=int(x.r.nunique()),links=len(x),levels=int(x.w.nunique()),one=float((x.w==1).mean()),mode=float(v.max()),equal=float((v**2).sum())))
json.dump(r,open('../results/e34_graphs.json','w')); print(r)
