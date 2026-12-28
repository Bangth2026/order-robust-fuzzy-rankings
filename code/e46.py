"""E46 (Section 6.3, Table S8j). The published test queries for FB15k-237 with a larger ComplEx: 1,000 complex dimensions, the size used by Arakelyan et al. (2021), against 128 in the other tables.
The queries, the calibration and the labels are those of e42.py bench.
usage: lp_train.py fb15k237 - 1000 16 0.05 0 d1000, then e46.py folder map shape queries     folder as for e42.py bench; writes ../results/e46_d1000_map_shape.jsonl"""
import sys; from e42 import *
import e38
class Large(Bench):
    def __init__(s,cal):
        super().__init__('fb15k237','complex','sigmoid'); z=np.load('../data/lp/fb15k237_d1000.npz'); s.e,s.r=z['e'],z['r']; s.d=s.e.shape[1]//2; s.cal=cal
        if cal=='platt': s.ab=s.fit()
if __name__=='__main__':
    folder,cal,tp,n=sys.argv[1:4]+[int(sys.argv[4])]; t0=time.time(); P=prepare(Large(cal)); print(P.d,getattr(P,'ab',''),flush=True); X=published(folder,P,tp,n,0)
    def it():
        for q,easy,hard,i in X:                          # answers and hard answers are those of the published files
            e38.truth=lambda P,q: easy|hard
            e38.reached=lambda d,q: easy
            r=label(P,q,tp); yield dict(cal=cal,model='complex',rank=P.d,tp=NM[tp],i=i,q=str(q),known=len(easy),**{k:v for k,v in r.items() if k in SMALL})
    write(f'../results/e46_d1000_{cal}_{NM[tp]}.jsonl',it()); print('large',cal,tp,round(time.time()-t0))
