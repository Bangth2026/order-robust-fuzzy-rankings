import sys,time
from t_chain_sat import *
n=int(sys.argv[1]); t=time.time(); C=Chain(n); print(n,'built',round(time.time()-t),flush=True)
# levels: 0<=1<=2 in degree. cost x<=y<=z ordering from Evans: x=9,y=12,z=16 => degree order z(0),y(1),x(2)
z,y,x=0,1,2
Q=tuple(sorted([x]*3+[y]*2+[z]*2)); PA=[tuple(sorted(p)) for p in([x]*4+[z]*3,[y]*3+[z]*3,[x]*5+[y]*3)]
print('Q',Q,PA); r=C.test(Q,PA,3); print('result',r and (r['lv'],r['Q']),round(time.time()-t)); 
if r: print(r['T'])
