"""Rewrites the released O*NET20K files (string names) as integer triples, numbered by first appearance (head before tail, train, val, test).
usage: prep_onet.py folder_with_train_valid_test ; writes ../data/onet/{train,val,test}.tsv, which fkg.load reads"""
import sys,os,pandas as pd
src=sys.argv[1]; os.makedirs('../data/onet',exist_ok=True)
F={o:pd.read_csv(f'{src}/{s}.tsv',sep='\t',header=None,names=['h','r','t','w'],dtype=dict(h=str,r=str,t=str)) for o,s in(('train','train'),('val','valid'),('test','test'))}
a=pd.concat(F.values()); e={k:i for i,k in enumerate(pd.unique(a[['h','t']].values.ravel()))}; r={k:i for i,k in enumerate(pd.unique(a.r))}
for o,x in F.items(): x.assign(h=x.h.map(e),r=x.r.map(r),t=x.t.map(e)).to_csv(f'../data/onet/{o}.tsv',sep='\t',header=False,index=False)
