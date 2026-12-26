"""Numbers of the parts that have left the paper: learned scales (ScaleFit) and path comparisons (ScaleAsk). usage: nums_other.py"""
import json,glob,numpy as np,pandas as pd
from scipy.stats import wilcoxon
import os; R=os.environ.get('RES','../results/')
class Once(dict):                       # a key may be set only once to one value
    def __setitem__(s,k,v):
        assert k not in s or s[k]==v,('number overwritten',k,s.get(k),v); super().__setitem__(k,v)
N=Once()
f2=lambda x:f'{x:.2f}'; f3=lambda x:f'{x:.3f}'; pc=lambda x:f'{100*x:.0f}'
NAME=dict(cn15k='CN15k',nl27k='NL27k',ppi5k='PPI5k',onet20k='O*NET20K',junyi='Junyi')
S=['MEN','WS353','MTurk771','SimLex','SimVerb','HyperLex','RW']; LONG=dict(MEN='MEN',WS353='WordSim-353',MTurk771='MTurk-771',SimLex='SimLex-999',SimVerb='SimVerb-3500',HyperLex='HyperLex',RW='Rare Words')
e4=pd.DataFrame([json.load(open(R+f'e4_{n}.json')) for n in S]).set_index('ds'); fx=[c for c in e4 if '/' in c]
N['npairs']=f"{e4.n.sum():,}"
E=pd.DataFrame([json.load(open(f)) for f in [f for f in glob.glob(R+'e16_*.json') if '_nowordnet_' in f and 'nodirect' not in f or '_crowd_' in f]+glob.glob(R+'e19_*_0.001.json')]).set_index(['v','n'])
E['bf']=[r[r.best_fixed] for _,r in E.iterrows()]; E['nor']=[r[r.best_nor] for _,r in E.iterrows()]
f0=lambda x:'n/a' if x!=x else f'{x:.3f}'
cols=['ukge/product','bf','nor','one_shape_const','rel_const','rel_shape','rel_const_oneshape','rel_affine','rel_full','gbdt_mono','numberbatch']
def tab(vs,lab):
    T=['| Set | Pairs | Prod. | Best fixed | Noisy- or | One scale | Rel. weight only | Rel. scales, no weight | Scale + rel. weight | Rel. affine | Rel. free | Mono. trees | Number- batch |','|:--|'+'--:|'*12]
    for v in vs:
        T.append(f'| *{lab[v]}* |'+' |'*12)
        for n in S: r=E.loc[(v,n)]; T.append(f"| {n} | {r.N:,} | "+' | '.join(f0(r[c]) for c in cols)+' |')
    return '\n'.join(T)
N['tabH']=tab(['full','nowordnet_nodirect'],dict(full='All',nowordnet_nodirect='Strict')); N['tabHA']=tab(['nowordnet','crowd'],dict(nowordnet='No WordNet',crowd='Crowd'))
ci=lambda x:f"{x[0]:+.3f} [{x[1]:.3f}, {x[2]:.3f}]"
CN={'rel_const_oneshape|bf':'w','one_shape_const|bf':'o','rel_full|rel_const_oneshape':'fw','rel_const_oneshape|rel_shape':'ws','rel_affine|rel_const_oneshape':'aw','rel_const_oneshape|one_shape_const':'wo','rel_full|nor':'fn','rel_const_oneshape|rel_const':'wr'}
for v,k in(('full','f'),('nowordnet','n'),('nowordnet_nodirect','s'),('crowd','c')):
    if v not in E.index.get_level_values(0): continue
    x=E.loc[v]
    for n in x.index:
        for c,l in CN.items():
            if c in x.ci[n]: N[f'{k}_{l}_{n}']=ci(x.ci[n][c])
        for c,l in(('bf','bf'),('rel_const_oneshape','W'),('rel_const','ro'),('numberbatch','nb'),('nor','nor')): N[f'{k}_{l}_{n}']=f0(x.loc[n,c])
    for c,l in CN.items(): N[f'{k}_{l}_win']=str(sum(z[c][1]>0 for z in x.ci if c in z)); N[f'{k}_{l}_lose']=str(sum(z[c][2]<0 for z in x.ci if c in z)); N[f'{k}_{l}_mean']=f"{np.nanmean([z[c][0] if c in z else np.nan for z in x.ci]):+.3f}"
    N[k+'_gm']=f"{(x.gbdt_mono-x.rel_const_oneshape).mean():+.3f}"; N[k+'_norbeat']=str(int((x.nor>x.rel_const_oneshape).sum())); N[k+'_nbwin']=str(int((x.numberbatch>x[['rel_full','rel_affine','rel_const_oneshape']].max(axis=1)).sum()))
cn=lambda x:'n/a' if x[0]!=x[0] or x[1]!=x[1] else ci(x)
T=['| Set | Shared minus best fixed | Shared minus one scale | Shared minus relation weight only | Affine minus shared | Free minus shared |','|:--|--:|--:|--:|--:|--:|']
for v,l in(('full','All'),('nowordnet_nodirect','Strict')):
    T.append(f'| *{l}* | | | | | |')
    for n in S: T.append(f'| {n} | '+' | '.join(cn(E.loc[(v,n)].ci[c]) for c in('rel_const_oneshape|bf','rel_const_oneshape|one_shape_const','rel_const_oneshape|rel_const','rel_affine|rel_const_oneshape','rel_full|rel_const_oneshape'))+' |')
N['tabCI']='\n'.join(T)
for l_ in('0.0001','0.01'):
    for n in('SimLex','HyperLex'): z_=json.load(open(R+f'e19_nowordnet_nodirect_{n}_{l_}.json')); N[f'l{l_[2:]}_{n}']=ci(z_['ci']['rel_full|rel_const_oneshape'])
# E15
r14=[]
for f in glob.glob(R+'e15_*.json'): r14+=[x for x in json.load(open(f)) if x['eps']!=0]
for f in glob.glob(R+'e18_*.json'): r14+=json.load(open(f))
q14=pd.DataFrame([dict(ds=x['ds'],tp=x['tp'],fam=x['fam'],eps=x['eps'],s=x['s'],B=b,c=min(c,10),ok=min(o,10),rc=rc,rk=rk,top=t,c0=z[0] if z else np.nan,t0=z[1] if z else np.nan,q=(x['ds'],x['seed'],x['q'])) for x in r14 for b,c,o,t,_,rc,rk,*z in x['o']]); q14['wrong']=q14.c-q14.ok; q14['rw']=q14.rc-q14.rk; q14['all']=q14.c>=10
N['s_nq']=str(q14.q.nunique()); BU=[0,2,5,10,20]; g_=np.random.default_rng(0); N['s_perg']=', '.join(f"{NAME[d]} {k}" for d,k in q14.groupby('ds').q.nunique().items())
bci=lambda d:(lambda bb:f"{np.mean(d):.1f} [{np.quantile(bb,.025):.1f}, {np.quantile(bb,.975):.1f}]")([g_.choice(d,len(d)).mean() for _ in range(3000)])
T=['| Selection of the comparison | 0 | 2 | 5 | 10 | 20 | All ten certified after 20 | In hidden top 10 after 10 |','|:--|'+'--:|'*7]
for st,l2 in(('random','two random answers'),('margin','open pair, smallest margin'),('open','random open pair'),('regret','largest regret'),('committee','ScaleAsk (even split)'),('lookahead','one-step lookahead')):
    z=q14[(q14.eps==0)&(q14.s==st)].groupby('B')[['c','all','top','c0','t0']].mean(); T.append(f'| {l2} | '+' | '.join(f'{z.c[b]:.1f}' for b in BU)+f' | {pc(z["all"][20])}% | {pc(z.top[10])}% |')
    for b in BU: N[f's_{st}_{b}']=f'{z.c[b]:.1f}'; N[f'sa_{st}_{b}']=pc(z['all'][b]); N[f'st_{st}_{b}']=pc(z.top[b]); N[f'sc_{st}_{b}']=f'{z.c0[b]:.1f}'; N['s_t0']=pc(z.t0[0])
N['tabS']='\n'.join(T)
T=['| Wrong replies | Votes per question | Certified | Of these wrong | Lists with a wrong certificate | Certified, tolerant | Of these wrong | Lists with a wrong certificate |','|:--|--:|--:|--:|--:|--:|--:|--:|']
li=lambda v:(lambda m,h:f'{100*m:.0f}% [{100*max(0,(m+1.92/len(v)-h)/(1+3.84/len(v))):.0f}, {100*(m+1.92/len(v)+h)/(1+3.84/len(v)):.0f}]')(v.mean(),1.96*np.sqrt(v.mean()*(1-v.mean())/len(v)+.9604/len(v)**2))
for eps,l1 in((.1,'10% of replies'),(-.5,'more often for close paths'),(.25,'25% of replies')):
    for st,v_ in(('committee',1),('committee3',3)):
        z=q14[(q14.eps==eps)&(q14.s==st)&(q14.B==20)]; T.append(f"| {l1} | {v_} | {z.c.mean():.1f} | {100*z.wrong.sum()/z.c.sum():.1f}% | {li(z.wrong>0)} | {z.rc.mean():.1f} | {100*z.rw.sum()/z.rc.sum():.1f}% | {li(z.rw>0)} |")
        k={.1:'u',-.5:'d',.25:'h'}[eps]; N[f'e_{k}{v_}_lw']=pc((z.wrong>0).mean()); N[f'e_{k}{v_}_lr']=pc((z.rw>0).mean()); N[f'e_{k}{v_}_c']=f'{z.c.mean():.1f}';N[f'e_{k}{v_}_w']=f'{100*z.wrong.sum()/z.c.sum():.1f}';N[f'e_{k}{v_}_rc']=f'{z.rc.mean():.1f}';N[f'e_{k}{v_}_rw']=f'{100*z.rw.sum()/z.rc.sum():.1f}'
N['tabE']='\n'.join(T)
pv=q14[(q14.eps==0)].pivot_table(index='q',columns=['s','B'],values='c')
for o in('open','margin','random','lookahead','regret'):
    for b in(5,10): 
        d=(pv[('committee',b)]-pv[(o,b)]).values; bb=[g_.choice(d,len(d)).mean() for _ in range(4000)]; N[f's_d_{o}_{b}']=f"{d.mean():+.2f} [{np.quantile(bb,.025):.2f}, {np.quantile(bb,.975):.2f}]"
N['s_ci10']=bci(pv[('committee',10)].values); N['s_ci0']=bci(pv[('committee',0)].values)
z=q14[(q14.eps==0)&(q14.s=='committee')]
for by in('ds','tp','fam'):
    for (d,b),v_ in z.groupby([by,'B']).c.mean().items(): N[f's_{d}_{b}']=f'{v_:.1f}'
for b in(0,10): N[f'jy3_{b}']=f"{z[(z.ds=='junyi')&(z.tp=='3p')&(z.B==b)].c.mean():.1f}"
N['s_wrong0']=str(int(q14[q14.eps==0].wrong.sum())); N['s_tot0']=f"{int(q14[q14.eps==0].c.sum()):,}"
zs=[]
for f in glob.glob(R+'e30_[!r]*.json'): zs+=json.load(open(f))
zs=pd.DataFrame([dict(mod=x['mod'],B=b,c=min(c,10),w=min(c,10)-min(o,10),q=(x['ds'],x['q'])) for x in zs for b,c,o,*_ in x['o']]); N['m_nq']=str(zs.q.nunique())
for (m_,b),z in zs.groupby(['mod','B']): N[f'm_{m_}_{b}']=f'{z.c.mean():.1f}'; zc_=globals().setdefault('zc_',{}); zc_[m_,b]=z.c.mean(); N[f'mw_{m_}_{b}']=f'{100*z.w.sum()/z.c.sum():.1f}'
for b in(0,10): N[f'm_c{b}']=f"{zc_['one',b]-zc_['sep',b]:.1f}"
# E11
j=json.load(open(R+'e11b.json'))
for k in('product','all_product','sim_product','one_shape','rel_shape','rel_affine','rel_full','rel_const_oneshape','gbdt','godel'): N['j_'+k]=f3(j[k])
N['j_n']=f"{j['N']:,}"
for k,v in j['ci'].items(): N['jc_'+k.replace('|','_')]=ci(v)
e2=pd.concat([pd.read_json(f,lines=True) for f in(R+'e2_cn15k.jsonl',R+'e2_ppi5k.jsonl')]); m=e2.groupby('ds')
T=['| Graph | Tasks | Gödel | Prod. | Łuk. | Ham. | Tuned | Fit, one | Fit, two | Certi- fied | Con- tested |','|:--|'+'--:|'*10]
for d in('cn15k','ppi5k'):
    x=m.get_group(d); T.append(f"| {NAME[d]} | {len(x)} | "+' | '.join(f3(x[c].mean()) for c in('te_godel','te_product','te_luk','te_hamacher','te_bestfam','te_fit1','te_fit2','acc_cert','cont_product'))+' |')
    N['e2n_'+d]=str(len(x)); 
    for c in('te_product','te_fit1','te_fit2','te_bestfam','acc_cert','cont_product','share_cert'): N[f'{c}_{d}']=f3(x[c].mean())
    z=np.array(x['d_product'].tolist()); N['e2w_'+d]=str((z[:,1]>0).sum()); N['e2l_'+d]=str((z[:,2]<0).sum())
N['tab3']='\n'.join(T)
e7=json.load(open(R+'e7.json')); pr={d:r['ukge/product'] for d,r in e4.iterrows()}; bf={d:r[fx].max() for d,r in e4.iterrows()}
N['tr_beat_p']=str(sum(v>pr[k.split('>')[1]] for k,v in e7.items())); N['tr_beat_b']=str(sum(v>bf[k.split('>')[1]] for k,v in e7.items())); N['tr_n']=str(len(e7))
T=['| Trained on | '+' | '.join(S)+' |','|:--|'+'--:|'*7]
for a in S: T.append(f'| {a} | '+' | '.join(f3(e7[a+'>'+b]) if a!=b else '' for b in S)+' |')
T.append('| Best of 16 fixed | '+' | '.join(f3(bf[b]) for b in S)+' |'); N['tab5']='\n'.join(T)
e5={n:{} for n in S}
for n in S:
    for f in glob.glob(R+f'e5_{n}_*.json'): e5[n].update({k:v for k,v in json.load(open(f)).items() if k in('ask','random')})
LAM={.01:{},.1:{},1.:{}}
for n in S:
    LAM[.1][n]=json.load(open(R+f'e8_{n}.json'))
    for l in(.01,1.): LAM[l][n]=json.load(open(R+f'lam/{n}_{l}.json'))
sc={l:{n:np.mean(LAM[l][n]['ask'][:4],0)[3:].mean() for n in S} for l in LAM}; pick={n:max(LAM,key=lambda l:np.mean([sc[l][m_] for m_ in S if m_!=n])) for n in S}; e8={n:LAM[pick[n]][n] for n in S}; N['lam_pick']=', '.join(sorted({f'{v:g}' for v in pick.values()}))
T=['| Set | Start, selection | 0 | 10 | 20 | 40 | 80 | 160 | 320 |','|:--|:--|'+'--:|'*7]
for n in S:
    for k,l in(('random','cold, random'),('ask','cold, committee')): T.append(f'| {n} | {l} |  | '+' | '.join(f3(x) for x in np.mean(e5[n][k],0))+' |')
    for k,l in(('random','warm, random'),('ask','warm, committee')): T.append(f'| {n} | {l} | '+' | '.join(f3(x) for x in np.mean(e8[n][k],0))+' |')
N['tab6']='\n'.join(T)
dw=[np.mean(e8[n]['ask'],0)[3:].mean()-np.mean(e8[n]['random'],0)[3:].mean() for n in S]; dc=[np.mean(e5[n]['ask'],0)[2:].mean()-np.mean(e5[n]['random'],0)[2:].mean() for n in S]
for k,x in(('ask',dw),('cold',dc)): N[k+'_gain']=f"{np.mean(x):+.3f}"; N[k+'_pos']=str(sum(v>0 for v in x)); N[k+'_p']=f'{wilcoxon(x).pvalue:.2f}'
ws=[np.mean(e8[n]['random'],0)[3]-np.mean(e5[n]['random'],0)[2] for n in S]; N['ws40']=f'{np.mean(ws):+.3f}'; N['ws40_pos']=str(sum(v>0 for v in ws)); N['ws40_p']=f'{wilcoxon(ws).pvalue:.2f}'
for n in S:
    N['w0_'+n]=f3(np.mean(e8[n]['ask'],0)[0]); N['w320_'+n]=f3(np.mean(e8[n]['ask'],0)[-1])
    for i,b in enumerate((10,20,40,80,160,320)): N[f'c{b}_{n}']=f3(np.mean(e5[n]['random'],0)[i]); N[f'wr{b}_{n}']=f3(np.mean(e8[n]['random'],0)[i+1])
e6=pd.DataFrame(json.load(open(R+'e6.json'))); z=e6[e6.rep<3].groupby('ds')[['certified','wrong']].max(); N['pl_c']=str(z.certified.sum()); N['pl_w']=str(z.wrong.sum()); q=e6.groupby(['eps','m'])[['fit','nominal']].mean()
N['pl_50']=f3(q.loc[(0,50),'fit']);N['pl_1000']=f3(q.loc[(0,1000),'fit']);N['pl_n']=f3(q.loc[(0,50),'nominal']);N['pl_e50']=f3(q.loc[(.2,50),'fit']);N['pl_e1000']=f3(q.loc[(.2,1000),'fit'])
# E21 respondents outside the model, E22 margin
e_=[]
for f in glob.glob(R+'e21_*.json'): e_+=json.load(open(f))
t_=pd.DataFrame([dict(mod=x['mod'],B=b,c=c,w=c-o_,rc=rc,rw=rc-rk) for x in e_ for b,c,o_,t0,nl,rc,rk,*_ in x['o']]).groupby(['mod','B']).sum(); nq_=len(e_)/4
for (m_,b),z in t_.iterrows(): N[f'x_{m_}_{b}_c']=f'{z.c/nq_:.1f}'; N[f'x_{m_}_{b}_w']=f'{100*z.w/max(z.c,1):.1f}'; N[f'x_{m_}_{b}_rc']=f'{z.rc/nq_:.1f}'; N[f'x_{m_}_{b}_rw']=f'{100*z.rw/max(z.rc,1):.1f}'
QT=[]
for f in glob.glob(R+'e21k_*.json'): QT+=json.load(open(f))['qt']
KD=np.zeros(3); z24=[]
for f in glob.glob(R+'e24k_*.json'): KD+=json.load(open(f))['kind']
for f in glob.glob(R+'e24_*.json'): z24+=json.load(open(f))
N['k_rep']=pc(KD[1]/KD.sum()); N['k_all']=f'{int(KD.sum()):,}'
z24=pd.DataFrame([dict(s=x['s'],B=o[0],st=o[7]) for x in z24 for o in x['o']])
for (a_,b_),v in z24.groupby(['s','B']).st.mean().items(): N[f'str_{a_}_{b_}']=f'{v:.1f}'
N['fam_steps']=str(sum(1 for q_,x in q14[(q14.eps==0)&(q14.s=='committee')&(q14.B==0)].groupby('q') if x.fam.iloc[0]=='steps'))
N['q_med']=f'{1000*np.median(QT):.0f}'; N['q_95']=f'{1000*np.quantile(QT,.95):.0f}'
for v,l in(('full','f'),('nowordnet_nodirect','s')):
    for c,k_ in(('rel_full|rel_const_oneshape','fw'),('rel_affine|rel_const_oneshape','aw')):
        z=[E.loc[(v,n)].ci[c] for n in S]; m=np.mean([a[0] for a in z]); se=np.sqrt(sum(((a[2]-a[1])/3.92)**2 for a in z))/7; N[f'{l}_{k_}_pool']=f'{m:+.3f} [{m-1.96*se:+.3f}, {m+1.96*se:+.3f}]'

T=['| Set | Product | Best fixed | One scale | Weight only | Shared scale and weights | Free curves | Embedding | Free minus shared |','|:--|'+'--:|'*8]
for n in S: r_=E.loc[('full',n)]; T.append(f"| {LONG[n]} | "+' | '.join(f0(r_[c]) for c in('ukge/product','bf','one_shape_const','rel_const','rel_const_oneshape','rel_full','numberbatch'))+f" | {ci(r_.ci['rel_full|rel_const_oneshape'])} |")
N['tab4s']='\n'.join(T); N['f_nb_win']=N['f_nbwin']
_a=[]
for f in glob.glob(R+'e18_*.json'): _a+=[x for x in json.load(open(f)) if x['eps']==0 and x['s']=='committee']
for t_ in('2p','2i','3p'): v_=[x['o'][0][1] for x in _a if x['tp']==t_]; N['b0_'+t_]=f'{np.mean(v_):.1f}'; N['bn_'+t_]=str(len(v_))
if __name__=='__main__':
    for k,v in N.items(): print(k,'=',v if len(v)<60 else '\n'+v)
