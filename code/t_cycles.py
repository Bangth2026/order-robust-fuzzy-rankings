"""Families for relations used twice each: does the graph on words {a,b}^k (edge: a proof flips a word) contain a cycle?"""
import itertools,sys
def cyc(F):
    k=len(F[0]); V=[tuple({(0,0):1,(0,1):0,(1,1):-1}[tuple(q)] for q in p) for p in F]; E={}
    for w in itertools.product((1,-1),repeat=k):   # 1: contains b_r, -1: contains a_r
        E[w]=[tuple(-x if y else x for x,y in zip(w,v)) for v in V if all(y==0 or x==y for x,y in zip(w,v))]
    alive=set(E)
    while True:
        d={w for w in alive if not any(z in alive for z in E[w])}
        if not d: return bool(alive)
        alive-=d
for f in sys.argv[1:]:
    print(f,[cyc(eval(l)) for l in open(f) if l.startswith('  ')])
