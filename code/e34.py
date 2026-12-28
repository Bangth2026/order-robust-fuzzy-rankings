"""usage: e34.py [graph ...]   without names all five; with names only these are read again
E34 (Table 3). Description of the five graphs as they are read by fkg.load: duplicates merged, no loops, no links of degree 0."""
import json,sys,os
from fkg import *
F='../results/e34_graphs.json'; A=('junyi','onet20k','cn15k','ppi5k','nl27k'); B=sys.argv[1:] or A; r=[z for z in json.load(open(F)) if z['ds'] not in B] if len(B)<5 else []
for n in B:
    x=load(n); v=x.w.value_counts(normalize=True)
    r.append(dict(ds=n,ent=len(set(x.h)|set(x.t)),rel=int(x.r.nunique()),links=len(x),levels=int(x.w.nunique()),one=float((x.w==1).mean()),mode=float(v.max()),equal=float((v**2).sum())))
r.sort(key=lambda z:A.index(z['ds'])); json.dump(r,open(F,'w')); print(r)
