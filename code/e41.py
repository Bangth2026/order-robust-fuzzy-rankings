"""E41 (Sections 4.4 and 6.2, Table S1l). Where is the harmonic criterion (Theorem 4) needed? If an answer has one undominated proof, a comparison with a rival is a set of
comparisons of two single proofs, for which Sorted-Pareto dominance is known to be exact. Only answers with two or more undominated proofs need the theorem.
Counts, on the queries of Table 4 (identifiers in e1cq_*), the listed answers and the pairs (listed answer, other answer) of this kind, among all and among those without a certificate.
usage: e41.py graph     writes ../results/e41_graph.json"""
import sys,json,ast,glob
from sampler import *
@nb.njit(cache=True)
def dom(W,off,A):                                        # out[i,j]: every proof of j is dominated by a proof of A[i]; rows of W are sorted degrees
    n=len(off)-1; out=np.zeros((len(A),n),nb.boolean)
    for i in range(len(A)):
        for j in range(n):
            allq=True
            for q in range(off[j],off[j+1]):
                ok=False
                for p in range(off[A[i]],off[A[i]+1]):
                    ok=True
                    for c in range(W.shape[1]):
                        if W[p,c]<W[q,c]: ok=False;break
                    if ok: break
                if not ok: allq=False;break
            out[i,j]=allq
    return out
if __name__=='__main__':
    n=sys.argv[1]; _,G=graph(n); R=[]
    for f in sorted(glob.glob(f'../results/e1cq_{n}_*.jsonl')):
        for l,l2 in zip(open(f),open(f.replace('e1cq','e1c'))):
            x=json.loads(l); y=json.loads(l2); assert x['tp']==y['tp'] and x['n']==y['n']; ts,V,off=pack(answers(G,ast.literal_eval(x['q']))); assert len(ts)==x['n']
            b=cost(G.u0,V,off); rows=np.flatnonzero((b[None]<b[:,None]-tol(n)).sum(1)<10); assert len(rows)==x['top']
            D=dom(V,off,rows); c=np.array(y['ord_c'],bool); assert (((~D).sum(1)<10)==c).all(); m=np.diff(off)[rows]>1; k=len(ts)-1; u=(~D).sum(1)
            R.append(dict(tp=x['tp'],top=len(rows),many=int(m.sum()),unc=int((~c).sum()),unc_many=int((m&~c).sum()),pairs=int(k*len(rows)),pairs_many=int(k*m.sum()),upairs=int(u.sum()),upairs_many=int(u[m].sum()),proofs=int(np.diff(off)[rows].max())))
    x=pd.DataFrame(R); x['s']=x.many/x.top; O=x.groupby('tp').agg(queries=('top','size'),top=('top','sum'),share=('s','mean'),many=('many','sum'),unc=('unc','sum'),unc_many=('unc_many','sum'),pairs=('pairs','sum'),pairs_many=('pairs_many','sum'),upairs=('upairs','sum'),upairs_many=('upairs_many','sum'),proofs=('proofs','max')).reset_index()
    O['ds']=n; print(O.to_string()); json.dump(O.to_dict('records'),open(f'../results/e41_{n}.json','w'),indent=1)
