import sys; sys.argv=['e12.py','none']
code=open('e12.py').read(); exec(code[:code.index("if src in('ppi5k'")]); exec(open('e11.py').read().split("def best(")[0])
P=[np.sort(np.c_[a,b][off[k]:off[k+1]][pre[off[k]:off[k+1]]],1) for k in range(N)]; use=[k for k in range(N) if len(P[k])]; sc={k:np.array([f(P[k]).max() for f in T]+[P[k].prod(1).max()]) for k in use}
f=lambda X,Y:all(((X>=q-1e-12).all(1)).any() for q in Y); C=[];M=[];Gg=[];O=[];K=[]
for i,j in zip(rng.choice(use,12000),rng.choice(use,12000)):
    if abs(y[i]-y[j])<1e-9: continue
    u,v=f(P[i],P[j]),f(P[j],P[i])
    if u and v: continue
    s=np.log(sc[i][-1]/sc[j][-1]); C.append(u or v);M.append(abs(s));Gg.append(np.mean(np.sign(sc[i][:7]-sc[j][:7])==np.sign(s)));O.append(.5 if s==0 else float((s>0)==(y[i]>y[j])));K.append(i)
r=boot(*map(np.array,(C,M,Gg,O,K))); json.dump(r,open('../results/e12_junyi.json','w')); print({k:np.round(v,3) for k,v in r.items()})
