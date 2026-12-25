"""Theorem 5(b): a t-norm on a 13-element chain (0..12, neutral 12). Exhaustive check of the axioms and of the violated ranking."""
import itertools,functools
from fractions import Fraction as F
T=[[int(v) for v in r.split()] for r in """0 0 0 0 0 0 0 0 0 0 0 0 0
0 0 0 0 0 0 0 0 0 0 0 0 1
0 0 0 0 0 0 0 0 0 0 0 1 2
0 0 0 0 0 0 0 0 0 0 1 1 3
0 0 0 0 0 0 0 0 0 1 1 1 4
0 0 0 0 0 0 0 0 1 1 1 2 5
0 0 0 0 0 0 0 1 1 1 2 3 6
0 0 0 0 0 0 1 1 1 2 2 4 7
0 0 0 0 0 1 1 1 1 3 4 4 8
0 0 0 0 1 1 1 2 3 3 5 6 9
0 0 0 1 1 1 2 2 4 5 5 7 10
0 0 1 1 1 2 3 4 4 6 7 8 11
0 1 2 3 4 5 6 7 8 9 10 11 12""".split('\n')]
R=range(13)
assert all(T[x][y]==T[y][x] for x in R for y in R) and all(T[x][12]==x for x in R)
assert all(T[x][y]<=T[x+1][y] for x in range(12) for y in R)
assert all(T[T[x][y]][z]==T[x][T[y][z]] for x in R for y in R for z in R)
m=lambda p:functools.reduce(lambda a,b:T[a][b],p)
Q=(9,10,11,11,12);P=[(9,9,9,12,12),(10,10,10,11,12),(11,)*5]
print('T(Q)=',m(Q),' T(P)=',[m(p) for p in P])
for t in(9,10,11): print(t,'mean count',sum(F(sum(d<=t for d in p),3) for p in P),'count of Q',sum(d<=t for d in Q))
