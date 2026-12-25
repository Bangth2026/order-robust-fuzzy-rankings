"""Exhaustive check of the set F for six relations used twice each (Theorem 6(b))."""
import json,itertools,sys
d=json.load(open(sys.argv[1])); fam=[tuple(v) for v in d['proofs']]; F=[tuple(v) for v in d['F']]; k=len(fam[0]); F=set(F); V=list(itertools.product((-1,0,1),repeat=k))
print(sorted(fam),[sum(c) for c in zip(*fam)],len(F),len(V)); assert (0,)*k in F and not any(v in F for v in fam)
assert all(v[:r]+(v[r]-1,)+v[r+1:] in F for v in F for r in range(k) if v[r]>-1)
a=lambda L:{tuple(x+y for x,y in zip(p,q)) for p in L for q in L}
print('swaps violated:',len(a(sorted(F))&a([v for v in V if v not in F])))
