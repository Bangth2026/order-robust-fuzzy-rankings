"""Puts the published copy of NELL995 (Ren and Leskovec, 2020; folder NELL-betae of huggingface.co/datasets/zihao-wang/complex-query-answering-dataset) into the form
that lp_train.py and e42.py bench read. The published graph holds every link in both directions, the second under a relation with the ending _reverse;
lp_train.py adds these itself, so only the first is written.
usage: prep_nell.py published out     published holds kgindex.json, {train,valid,test}_kg.tsv, test-qaa.json; writes out/{train,valid,test}.txt, names.txt, kgindex.json and links the other two files"""
import sys,os,json
src,out=sys.argv[1:3]; os.makedirs(out,exist_ok=True); K=json.load(open(src+'/kgindex.json')); E={v:k for k,v in K['e'].items()}; R={v:k for k,v in K['r'].items()}; END='_reverse'
def read(f): return {tuple(map(int,l.split())) for l in open(f'{src}/{f}_kg.tsv')}
a,b,c=map(read,('train','valid','test')); assert a<=b<=c
for s,x in(('train',a),('valid',b-a),('test',c-b)):
    y=[(E[h],R[r],E[t]) for h,r,t in sorted(x) if not R[r].endswith(END)]; assert 2*len(y)==len(x)
    with open(f'{out}/{s}.txt','w') as f: f.writelines('\t'.join(z)+'\n' for z in y)
    print(s,len(y))
e=sorted({E[z] for h,_,t in a for z in(h,t)}); r=sorted({R[q] for _,q,_ in a if not R[q].endswith(END)}); assert len(e)==len(E) and 2*len(r)==len(R)      # the numbering of lp_train.py
with open(out+'/names.txt','w') as f: f.writelines(f'e\t{x}\n' for x in e); f.writelines(f'r\t{x}\n' for x in r)
json.dump(dict(e=K['e'],r={('-'+k[:-len(END)] if k.endswith(END) else '+'+k):v for k,v in K['r'].items()}),open(out+'/kgindex.json','w'))
for f in('train_kg.tsv','test-qaa.json'):
    if not os.path.exists(f'{out}/{f}'): os.symlink(os.path.abspath(f'{src}/{f}'),f'{out}/{f}')
