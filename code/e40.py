"""E40 (Section 6.3). Step 6 of Algorithm 1 for intersections of two links on the scores of a link predictor and convex generators: for every answer that has neither
a certificate nor a scale under which it falls, a mixed integer programme looks for one scale under which k rivals win at the same time.
The degrees enter through 1-d, divided by the largest value that occurs, which changes no comparison under this class.
usage: e40.py [cells such as codexm_complex_qto, all if left out]     updates ../results/e40_2i.json; two cells at a time"""
import json,glob,ast,sys,os; from multiprocessing import get_context; from e38 import *; from e33 import programme
def cell(f):
    X=[json.loads(l) for l in open(f)]; Y=[x for x in X if 'cvx_fall' in x and any(not c and not z for c,z in zip(x['cvx_cert'],x['cvx_fall']))]; c=collections.Counter(ds=X[0]['ds'],model=X[0]['model'],cal=X[0]['cal'],stays=0,falls=0,open=0)
    if Y: P=prepare(Model(X[0]['ds'],X[0]['model'],X[0]['cal']))
    for x in Y:
        rec,Q,V,O,rows,ix,esc_,F=label(P,ast.literal_eval(x['q']),'i2',full=True); assert rec['a']==x['a'] and rec['cvx_cert']==x['cvx_cert']
        for g,a in enumerate(rows):
            if rec['cvx_cert'][g] or rec['cvx_fall'][g]: continue
            w=np.flatnonzero(esc_['cvx',g]); pa=-np.expm1(-F[g]); pr=-np.expm1(-V[w]); Z=np.vstack([pa,pr]); Z=Z/Z.max(); kn=np.unique(np.r_[0.,Z.ravel()]); kn=kn[kn<Z.max()]
            H=np.maximum(Z[:,:,None]-kn,0).sum(1)/(1-kn); own=O[w]; riv=[(np.flatnonzero(own==o)+len(pa)).tolist() for o in np.unique(own)]; gap,s=programme(H,list(range(len(pa))),riv); win=0
            if s is not None: v=H@s; win=sum(min(v[q] for q in r)<v[:len(pa)].min()-1e-9 for r in riv)
            z='falls' if win>=10 else 'stays' if gap is not None and gap<=1e-6 else 'open'; c[z]+=1; x['cvx_fall'][g]=int(z=='falls')
    c['share_stays']=float(np.mean([np.mean([not q and not z for q,z in zip(x['cvx_cert'],x['cvx_fall'])]) for x in X if 'cvx_fall' in x])); print(dict(c),flush=True); return dict(c)
if __name__=='__main__':
    OUT='../results/e40_2i.json'; R={(x['ds'],x['model'],x['cal']):x for x in json.load(open(OUT))} if os.path.exists(OUT) else {}
    with get_context('spawn').Pool(2) as p:
        for x in p.imap_unordered(cell,[f for f in sorted(glob.glob('../results/e38_*_2i.jsonl')) if not sys.argv[1:] or f[len('../results/e38_'):-len('_2i.jsonl')] in sys.argv[1:]]): R[x['ds'],x['model'],x['cal']]=x; json.dump([R[k] for k in sorted(R)],open(OUT,'w'),indent=1)
