import json,glob,numpy as np,pandas as pd
from scipy.stats import wilcoxon
import os; R=os.environ.get('RES','../results/')
class Once(dict):                       # a key may be set only once to one value
    def __setitem__(s,k,v):
        assert k not in s or s[k]==v,('number overwritten',k,s.get(k),v); super().__setitem__(k,v)
N=Once()
f2=lambda x:f'{x:.2f}'; f3=lambda x:f'{x:.3f}'; pc=lambda x:f'{100*x:.0f}'
NAME=dict(cn15k='CN15k',nl27k='NL27k',ppi5k='PPI5k',onet20k='O*NET20K',junyi='Junyi')
def withid(f):                         # results of e1c.py with the query identifiers written by e1cq.py for the same draws
    x=pd.read_json(f,lines=True); q=pd.read_json(f.replace('e1c_','e1cq_'),lines=True); assert len(x)==len(q) and (x.n==q.n).all() and (x.top==q.top).all() and (x.tp==q.tp).all(); return x.assign(q=q.q,seed=int(f.split('_')[-1][:-6]))
e1=pd.concat([withid(f) for f in sorted(glob.glob(R+'e1c_*.jsonl'))]); g=e1.groupby(['ds','tp'])
order=['nl27k','cn15k','junyi','onet20k','ppi5k']; tp=['2p','3p','2i','pi']
_b=np.random.default_rng(11)
def boot(x,c,n=2000):                   # bootstrap means that resample distinct queries together with their repetitions
    a=x.groupby('q')[c].agg(['sum','size']).values; j=_b.integers(0,len(a),(n,len(a))); return a[j,0].sum(1)/a[j,1].sum(1)
def ci(v,n=2000): v=np.asarray(v); m=v[_b.integers(0,len(v),(n,len(v)))].mean(1); return np.quantile(m,[.025,.975])
T=['| Graph | Query | Queries (distinct) | Certified [95%] | Range of samples | Strictly certified | Shown to fall | Convex: certified [95%] | Convex: strictly |','|:--|:--|--:|--:|--:|--:|--:|--:|--:|']
RJ=pd.concat([pd.DataFrame(json.load(open(f))) for f in glob.glob(R+'e1c_rej_*.json')]).fillna(0); rj=RJ.groupby(['ds','tp']).sum()
T2=['| Graph | Query | Draws | Kept | Fewer than 20 answers | More than 1,500 | Ties | Mean answers | Same under Gödel | ρ = 1.1 | ρ = 1.5 |','|:--|:--|'+'--:|'*9]
for d in order:
    for t in tp:
        if (d,t) not in g.groups: continue
        x=g.get_group((d,t)); a,b=100*np.quantile(boot(x,'cert_None'),[.025,.975]); a2,b2=100*np.quantile(boot(x,'cvx'),[.025,.975]); sm=100*x.groupby('seed').cert_None.mean(); assert len(sm)==5
        T.append(f"| {NAME[d]} | {t} | {len(x)} ({x.q.nunique()}) | {pc(x.cert_None.mean())}% [{a:.0f}, {b:.0f}] | {sm.min():.0f} to {sm.max():.0f}% | {pc(x.strict.mean())}% | {pc(x.fall_None.mean())}% | {pc(x.cvx.mean())}% [{a2:.0f}, {b2:.0f}] | {pc(x.cvx_strict.mean())}% |")
        z=rj.loc[(d,t)]; assert z.got==len(x); T2.append(f"| {NAME[d]} | {t} | {int(z.tries):,} | {int(z.got)} | {int(z.few):,} | {int(z.many):,} | {int(z.ties):,} | {x.n.mean():.0f} | {pc(x.c_godel.mean())}% | {pc(x['cert_1.1'].mean())}% | {pc(x['cert_1.5'].mean())}% |")
assert 'big' not in RJ; N['tabRej']='\n'.join(T2)
N['tab1']='\n'.join(T); N['nq']=str(len(e1)); gr=e1[e1.ds!='nl27k'].groupby(['ds','tp'])
N['cert_min']=pc(gr.cert_None.mean().min()); N['cert_max']=pc(gr.cert_None.mean().max()); N['cert_mean']=pc(gr.cert_None.mean().mean()); N['nl_min']=pc(e1[e1.ds=='nl27k'].groupby('tp').cert_None.mean().min()); N['nl_max']=pc(e1[e1.ds=='nl27k'].groupby('tp').cert_None.mean().max())
gap=1-g.cert_None.mean()-g.fall_None.mean(); N['gap_mean']=f'{100*gap.mean():.1f}'; N['gap_max']=f'{100*gap.max():.1f}'
N['c11_mean']=pc(gr['cert_1.1'].mean().mean()); N['c15_mean']=pc(gr['cert_1.5'].mean().mean()); N['god_mean']=pc(1-gr.c_godel.mean().mean())
N['named_max']=pc(1-gr[['c_godel','c_luk','c_hamacher','c_yager2','c_schweizer','c_frank']].mean().min(axis=1).max())
N['ngr']=str(len(gr)); z4=e1[e1.ds!='nl27k']; N['ntot']=f'{len(e1):,}'; N['n4']=f'{len(z4):,}'; N['st_mean']=pc(gr.strict.mean().mean()); N['tie_mean']=pc(gr.tied.mean().mean()); N['cert_q']=pc(z4.cert_None.mean()); N['st_q']=pc(z4.strict.mean()); N['l10']=pc((z4.top>10).mean()); N['lmax']=str(z4.top.max()); ut_=z4[z4.top<=10].groupby(['ds','tp']).cert_None.mean(); assert len(ut_)==len(gr); N['cert_untied']=pc(ut_.mean()); N['ndist']=f"{e1.groupby('ds').q.nunique().sum():,}"; gd_=gr.cert_None.mean(); gc_=gr.cvx.mean(); k_=('onet20k','3p'); N['gra_o_x']=pc(gd_.loc[['junyi','onet20k']].drop(k_).mean()); N['gra_c_x']=pc(gc_.loc[['junyi','onet20k']].drop(k_).mean()); zz_=rj.loc[('cn15k','2i')]; N['cn2i_rej']=f'{100*(1-zz_.got/zz_.tries):.1f}'; N['cn2i_few']=f'{100*zz_.few/zz_.tries:.0f}'; N['st_nl']=pc(e1[e1.ds=='nl27k'].groupby('tp').strict.mean().mean())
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
# E17
e17=pd.concat([pd.DataFrame(json.load(open(f))) for f in glob.glob(R+'e29_[!r]*.json')],ignore_index=True); p_=np.concatenate(e17.pr);c_=np.concatenate(e17.c).astype(bool);s_=np.concatenate(e17.s).astype(bool); w_=np.concatenate([np.full(len(x),1/len(x)) for x in e17.pr]); av=lambda m,x:np.average(x[m],weights=w_[m])
N['g_nq']=str(len(e17)); N['g_cert']=pc(np.average(c_,weights=w_)); N['g_stable']=pc(np.average(s_,weights=w_)); N['g_su']=pc(np.average(s_&~c_,weights=w_)); N['g_su95']=pc(av(s_&~c_,p_<.95)); N['g_u95']=pc(av(~c_,p_<.95)); N['g_u50']=pc(av(~c_,p_<.5)); N['g_all95']=pc(np.average(p_<.95,weights=w_)); N['g_u100']=pc(av(~c_,p_>=1))
d20=pd.concat([pd.DataFrame(json.load(open(f))) for f in glob.glob(R+'e32_[!r]*.json')])
T=['| Graph | Open, ±0.05 | Certi- fied, ±0.05 | Margin, ±0.05 | At equal margin, ±0.05 | Open, ±0.10 | Certi- fied, ±0.10 | Margin, ±0.10 | At equal margin, ±0.10 | Certified but tied |','|:--|'+'--:|'*9]; md_=[]; mg_=[]
for d_ in('cn15k','junyi','onet20k','ppi5k'):
    y=d20[(d20.ds==d_)&d20.cert&(d20.e==.05)]; o_=[]
    for e in(.05,.1):
        x=d20[(d20.ds==d_)&(d20.e==e)&~d20.tie]; c=x[x.cert]; m=x.sort_values('margin',ascending=False,kind='stable')[:len(c)]; mg_.append(m.stay.mean()-c.stay.mean())
        z=x.assign(b=pd.qcut(x.margin,10,labels=False,duplicates='drop')).groupby(['b','cert']).stay.agg(['mean','size']).unstack(); w=np.minimum(z['size'][True].fillna(0),z['size'][False].fillna(0)); md=np.nansum((z['mean'][True]-z['mean'][False])*w)/w.sum(); md_.append(md)
        o_+=[pc(x[~x.cert].stay.mean())+'%',f'{100*c.stay.mean():.1f}%',f'{100*m.stay.mean():.1f}%',f'{100*md:+.0f}'.replace('+0','0').replace('-0','0')]
    T.append(f'| {NAME[d_]} | '+' | '.join(o_)+f' | {pc(y.tie.mean())}% |'); 
    if y.tie.any(): N[f'ts_{d_}']=pc(y[y.tie].stay.mean())
N['md_min']=f'{100*min(md_):.0f}'; N['md_max']=f'{100*max(md_):.0f}'
N['tabN']='\n'.join(T); N['mg_ge']=str(sum(v>=0 for v in mg_)); N['mg_n']=str(len(mg_)); N['mg_min']=f'{100*min(mg_):+.1f}'; N['mg_max']=f'{100*max(mg_):+.1f}'
N['fall15']=pc(np.nan_to_num((gr['fall_1.5'].mean()/gr.fall_None.mean())).mean()); N['fall2']=pc((gr['fall_2'].mean()/gr.fall_None.mean()).mean())
N['mix1']=str(int(e1.mix_None.sum())); N['lp1']=f"{int(e1.lp_None.sum()):,}"; N['topn']=f"{e1.groupby(['ds','tp']).top.mean().min():.0f} to {e1.groupby(['ds','tp']).top.mean().max():.0f}"
# E12
T=['| Judgements | Pairs | Certified | Correct, certified | Correct, open | Correct, same number of largest margins | Certified minus open at equal margin |','|:--|'+'--:|'*6]
for n,l in(('cn15k','CN15k direct links'),('ppi5k','PPI5k direct links'),('MEN','MEN'),('WS353','WordSim-353'),('MTurk771','MTurk-771'),('SimLex','SimLex-999'),('SimVerb','SimVerb-3500'),('HyperLex','HyperLex'),('RW','Rare Words'),('junyi','Junyi prerequisites')):
    c=json.load(open(R+f'e12_{n}.json')); T.append(f"| {l} | {c['n']:,} | {pc(c['share'])}% | {pc(c['acc_cert'])}% | {pc(c['acc_open'])}% | {pc(c['acc_margin'])}% | {100*c['matched']:+.0f} [{100*c['ci_matched'][0]:.0f}, {100*c['ci_matched'][1]:.0f}] |")
    for k in('share','acc_cert','acc_open','acc_margin'): N[f'm_{k}_{n}']=pc(c[k])
N['tabM']='\n'.join(T)
# E13
d=pd.concat([pd.DataFrame(json.load(open(f))) for f in glob.glob(R+'e13_*.json')]); T=['| Graph | Links | Queries | Mean answers | k = 1 | k = 5 | k = 10 | k = 20 | Pairs sent to the LP | Median time (s) | Longest (s) |','|:--|'+'--:|'*10]
for (a_,m_),x in d.groupby(['ds','m']): T.append(f"| {NAME[a_]} | {m_} | {len(x)} | {x.n.mean():.0f} | "+' | '.join(pc(x[f'cert{k}'].mean())+'%' for k in(1,5,10,20))+f" | {100*x.nlp.sum()/x.pairs.sum():.1f}% | {x.t_cert.median():.3f} | {x.t_cert.max():.2f} |")
N['tabK']='\n'.join(T); N['t_med']=f'{1000*d.t_cert.median():.0f}'; N['t_95']=f'{d.t_cert.quantile(.95):.2f}'; N['t_max']=f'{d.t_cert.max():.0f}'; N['lp_share']=f'{100*d.nlp.sum()/d.pairs.sum():.1f}'
N['k_same_4']=pc(d[d.m==4].groupby('ds').cert10.mean().mean());N['k_same_2']=pc(d[d.m==2].groupby('ds').cert10.mean().mean());N['mix4']=str(int(d[d.m==4].mix.sum()));N['pairs4']=f'{int(d[d.m==4].pairs.sum()):,}'
# E11
j=json.load(open(R+'e11b.json'))
for k in('product','all_product','sim_product','one_shape','rel_shape','rel_affine','rel_full','rel_const_oneshape','gbdt','godel'): N['j_'+k]=f3(j[k])
N['j_n']=f"{j['N']:,}"
for k,v in j['ci'].items(): N['jc_'+k.replace('|','_')]=ci(v)
# CI for E1 mean certified share, resampling queries within cells
cl=[x.cert_None.values for _,x in gr]; bb=[np.mean([g_.choice(c,len(c)).mean() for c in cl]) for _ in range(2000)]; N['cert_ci']=f"[{100*np.quantile(bb,.025):.0f}, {100*np.quantile(bb,.975):.0f}]"; g4=1-gr.cert_None.mean()-gr.fall_None.mean(); N['gap4']=f'{100*g4.mean():.1f}'; N['gap4max']=f'{100*g4.max():.1f}'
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
e23=pd.concat([pd.DataFrame(json.load(open(f))) for f in glob.glob(R+'e31_[!r]*.json')]); e23=e23[e23.groupby(['ds','tp']).one.transform('size')>=10]; g4=e23.groupby(['ds','tp'])[['one','sep','one_s','sep_s']].mean().mean()
for c_ in g4.index: N[f'r_{c_}']=pc(g4[c_])
N['r_n']=str(len(e23)); g5=e23.groupby(['ds','tp'])[['one','sep']].mean(); w5=(g5.one-g5.sep).idxmax(); N['r_worst']=NAME[w5[0]]+' '+w5[1]; N['r_w0']=pc(g5.sep[w5]); N['r_w1']=pc(g5.one[w5])
N['fam_steps']=str(sum(1 for q_,x in q14[(q14.eps==0)&(q14.s=='committee')&(q14.B==0)].groupby('q') if x.fam.iloc[0]=='steps'))
N['q_med']=f'{1000*np.median(QT):.0f}'; N['q_95']=f'{1000*np.quantile(QT,.95):.0f}'
d22=pd.concat([pd.DataFrame(json.load(open(f))) for f in glob.glob(R+'e29_[!r]*.json')]); o22=pd.DataFrame([(p,c,m,s) for _,x in d22.iterrows() for p,c,m,s in zip(x.pr,x.c,x.mg,x.s)],columns=['p','c','m','s']); o22['bad']=o22.p<.95; o22['r']=o22.m.rank(ascending=False,method='first')
N['v_cert']=pc(o22.c.mean()); N['v_marg']=pc(o22[o22.r<=o22.c.sum()].bad.mean()); N['v_named']=pc(o22[o22.s].bad.mean()); N['v_nm']=pc(o22[o22.r<=o22.s.sum()].bad.mean()); N['v_nshare']=pc(o22.s.mean()); assert not o22[o22.c].bad.any()
for v,l in(('full','f'),('nowordnet_nodirect','s')):
    for c,k_ in(('rel_full|rel_const_oneshape','fw'),('rel_affine|rel_const_oneshape','aw')):
        z=[E.loc[(v,n)].ci[c] for n in S]; m=np.mean([a[0] for a in z]); se=np.sqrt(sum(((a[2]-a[1])/3.92)**2 for a in z))/7; N[f'{l}_{k_}_pool']=f'{m:+.3f} [{m-1.96*se:+.3f}, {m+1.96*se:+.3f}]'

T=['| Set | Product | Best fixed | One scale | Weight only | Shared scale and weights | Free curves | Embedding | Free minus shared |','|:--|'+'--:|'*8]
for n in S: r_=E.loc[('full',n)]; T.append(f"| {LONG[n]} | "+' | '.join(f0(r_[c]) for c in('ukge/product','bf','one_shape_const','rel_const','rel_const_oneshape','rel_full','numberbatch'))+f" | {ci(r_.ci['rel_full|rel_const_oneshape'])} |")
N['tab4s']='\n'.join(T); N['v_300']=pc((~o22[o22.p>=1].c).mean()); N['f_nb_win']=N['f_nbwin']

d13=pd.concat([pd.DataFrame(json.load(open(f))) for f in glob.glob(R+'e13_*.json')]); d4=d13[d13.m==4]; N['nlp4']=f"{int(d4.nlp.sum()):,}"
e26=pd.concat([pd.DataFrame(json.load(open(f))) for f in glob.glob(R+'e26_*.json')]); N['e26_mix']='none' if e26.mix.sum()==0 else str(int(e26.mix.sum())); N['e26_lp']=f"{int(e26.lp.sum()):,}"; N['e26_pairs']=f"{int(e26.pairs.sum()):,}"
N['e26_c22']=pc(e26[e26.sep].groupby('ds').cert.mean().mean()); N['e26_c5']=pc(e26[e26.tp.astype(str)=='5'].groupby('ds').cert.mean().mean())
e25=pd.concat([pd.read_json(f,lines=True) for f in glob.glob(R+'e25_*.jsonl')]); N['never_mean']=pc(e25[e25.ds!='nl27k'].groupby(['ds','tp']).never.mean().mean())

N['st25_mean']=pc(e25[e25.ds!='nl27k'].groupby(['ds','tp']).strict.mean().mean()); e26['tp']=e26.tp.astype(str)
z=lambda q:f"{int(q.lp.sum()):,}"; N['e26_lp5']=z(e26[e26.tp=='5']); N['e26_lp22']=z(e26[e26.sep]); N['e26_lp4']=z(e26[(e26.tp=='22')&~e26.sep]); assert e26.mix.sum()==0
T=['| Graph | Pattern | Scales | Queries | Mean answers | Certified | Pairs | Settled by dominance | Sent to the LP |','|:--|:--|:--|--:|--:|--:|--:|--:|--:|']
for (t_,s_,d_),x in e26.groupby(['tp','sep','ds']): T.append(f"| {NAME[d_]} | {'five links' if t_=='5' else 'four links' if d_=='junyi' else 'two relations twice'} | {'separate' if s_ else 'one'} | {len(x)} | {x.n.mean():.0f} | {pc(x.cert.mean())}% | {int(x.pairs.sum()):,} | {int(x.dom.sum()):,} | {int(x.lp.sum()):,} |")
N['tabP']='\n'.join(T)
sc=json.load(open('../proofs/cert5.scales.json')); N['cert_n']=f'{len(sc):,}'; N['cert_ent']=str(max(map(max,sc))); N['cert_cl']=f"{int(__import__('gzip').open('../proofs/cert5.cnf.gz','rt').readline().split()[-1]):,}"; N['cert_steps']=f"{sum(1 for l in open('../proofs/cert5.drat') if l.strip() and l[0]!='d'):,}"
pg=gr.cert_None.mean().groupby(level=0).mean(); N['cg_min']=pc(pg.min()); N['cg_max']=pc(pg.max()); 
for d in pg.index: N['cg_'+d]=pc(pg[d])
GR=dict(gra=['junyi','onet20k'],con=['cn15k','ppi5k'])
for k_,ds_ in GR.items():
    q_=e1[e1.ds.isin(ds_)].groupby(['ds','tp'])
    for c_,l_ in(('cert_None','o'),('strict','os'),('cvx','c'),('cvx_strict','cs')): N[f'{k_}_{l_}']=pc(q_[c_].mean().mean())
    N[k_+'_n']=str(len(q_)); N[k_+'_min']=pc(q_.cert_None.mean().min()); N[k_+'_max']=pc(q_.cert_None.mean().max()); N[k_+'_cmin']=pc(q_.cvx.mean().min()); N[k_+'_cmax']=pc(q_.cvx.mean().max())
    v_=[x for _,x in q_]
    for c_,l_ in(('cert_None','o'),('cvx','c')):
        bb=np.mean([boot(x,c_) for x in v_],0); N[f'{k_}_{l_}_ci']=f"[{100*np.quantile(bb,.025):.0f}, {100*np.quantile(bb,.975):.0f}]"
N['cvx_mean']=pc(gr.cvx.mean().mean()); N['cvx_min']=pc(gr.cvx.mean().min()); N['cvx_max']=pc(gr.cvx.mean().max()); N['cvx_st']=pc(gr.cvx_strict.mean().mean())
nlx=e1[e1.ds=='nl27k'].groupby('tp').cvx.mean(); N['nl_cvx']=pc(nlx.min())
N['half']=pc(((gr.cvx.mean()-gr.cert_None.mean())/(1-gr.cert_None.mean())).mean())
z4=e1[e1.ds!='nl27k']
o_=np.concatenate(z4.ord_c.tolist()).astype(bool); c_=np.concatenate(z4.cvx_c.tolist()).astype(bool); p_=np.concatenate(z4.cvx_p.tolist()); w_=np.concatenate([np.full(len(x),1/len(x)) for x in z4.cvx_p])
N['cx_drop']=pc(np.average(p_[~c_]<.95,weights=w_[~c_])); N['cx_stay']=pc(np.average(p_[~c_]==1,weights=w_[~c_])); assert (p_[c_]==1).all() and (c_|~o_).all()
rg=e1.groupby(['ds','tp','seed']).cert_None.mean().unstack(); N['smp_max']=f"{100*(rg.max(axis=1)-rg.min(axis=1)).max():.0f}"; m5=rg.drop('nl27k').mean(); N['smp_lo']=pc(m5.min()); N['smp_hi']=pc(m5.max())
sy=pd.read_json(R+'synthetic.jsonl',lines=True); sy['s_']=100*sy['mix']/(sy['mix']+sy.dom); T=['| Links | '+' | '.join(f'{n} proofs' for n in(3,10,30,100))+' |','|--:|'+'--:|'*4]
for m_ in(4,5,6,8,10): T.append(f'| {m_} | '+' | '.join(f"{sy[(sy.m==m_)&(sy.n==n)].s_.iloc[0]:.2f}%" for n in(3,10,30,100))+' |')
N['tabSyn']='\n'.join(T); N['syn4']=f"{sy[sy.m==4].s_.max():.1f}"; N['syn10']=f"{sy[sy.m==10].s_.max():.1f}"; N['synN']=f"{int(sy.N.iloc[0]):,}"
_a=[]
for f in glob.glob(R+'e18_*.json'): _a+=[x for x in json.load(open(f)) if x['eps']==0 and x['s']=='committee']
for t_ in('2p','2i','3p'): v_=[x['o'][0][1] for x in _a if x['tp']==t_]; N['b0_'+t_]=f'{np.mean(v_):.1f}'; N['bn_'+t_]=str(len(v_))
N['cvx_open']=str(100-int(N['cvx_mean']))
# Table 5 (ties) and Supplement S1: shares by number of answers (S1f) and with a lower limit of 11 answers (S1g)
for k_,ds_ in dict(gra=['junyi','onet20k'],con=['cn15k','ppi5k'],all=['junyi','onet20k','cn15k','ppi5k']).items(): N[k_+'_top']=f"{e1[e1.ds.isin(ds_)].groupby(['ds','tp']).top.mean().mean():.1f}"
BN=[19,30,50,100,300,1500]; LB=['20 to 30','31 to 50','51 to 100','101 to 300','301 to 1,500']; COL=['cert_None','strict','cvx','cvx_strict']; T=['| Graphs | Answers | Queries | All scales | All scales, ties against | Convex | Convex, ties against |','|:--|:--|'+'--:|'*5]
for k_,ds_ in GR.items():
    x=e1[e1.ds.isin(ds_)]; x=x.assign(b=pd.cut(x.n,BN,labels=LB)); 
    for i_,l_ in enumerate(LB): y=x[x.b==l_]; N[f'na_{k_}_{i_+1}']=pc(y.cert_None.mean()); T.append(f"| {', '.join(NAME[d] for d in ds_)} | {l_} | {len(y)} | "+' | '.join(pc(y[c].mean())+'%' for c in COL)+' |')
N['tabNA']='\n'.join(T)
e28=pd.concat([pd.read_json(f,lines=True) for f in glob.glob(R+'e28_[!r]*.jsonl')]); r28=pd.concat([pd.DataFrame(json.load(open(f))) for f in glob.glob(R+'e28_rej_*.json')]).fillna(0).groupby(['ds','tp']).sum(); g28=e28.groupby(['ds','tp']); CL=['cert','strict','cvx','cvx_strict']
T=['| Graph | Query | Draws | Kept | Mean answers | All scales | All scales, ties against | Convex | Convex, ties against | All scales, limit 20 |','|:--|:--|'+'--:|'*8]
for d in order:
    for t in tp:
        if (d,t) not in g28.groups or (d,t) not in gr.groups: continue
        x=g28.get_group((d,t)); assert len(x)==r28.kept[(d,t)]; T.append(f"| {NAME[d]} | {t} | {int(r28.draws[(d,t)]):,} | {len(x)} | {x.n.mean():.0f} | "+' | '.join(pc(x[c].mean())+'%' for c in CL)+f" | {pc(gr.cert_None.mean()[(d,t)])}% |")
N['tabLow']='\n'.join(T); N['lo_up']=str(sum(g28.cert.mean()[i]>gr.cert_None.mean()[i] for i in gr.groups)); N['lo_n']=f"{len(e28):,}"; N['lo_extra']=', '.join(f'{NAME[d]} {t} {len(x)}' for (d,t),x in g28 if (d,t) not in gr.groups) or 'none'; m28=g28[CL].mean(); m28=m28[m28.index.isin(gr.groups)]
for k_,ds_ in GR.items():
    for c_,l_ in zip(CL,('o','os','c','cs')): N[f'lo_{k_}_{l_}']=pc(m28[m28.index.get_level_values(0).isin(ds_)][c_].mean())
# E33: complete labels (Table 4), description of the graphs (Table 3)
e33=[]
for f in glob.glob(R+'e33_*.jsonl'): v_=f[:-6].split('e33_')[1].split('_'); e33.append(pd.read_json(f,lines=True).assign(seed=int(v_[1]),mp=v_[2] if len(v_)>2 else 'own'))
e33=pd.concat(e33,ignore_index=True); o33=e33[e33.mp=='own']; g33=o33.groupby(['ds','tp']); assert len(o33)==len(e1)
for a_,b_ in(('all_cert','cert_None'),('all_strict','strict'),('cvx_cert','cvx'),('cvx_strict','cvx_strict')): assert np.allclose(g33[a_].mean(),e1.groupby(['ds','tp'])[b_].mean())
assert (o33.all_s==0).all() and (o33['all_?']==0).all()          # every answer that is not certified falls under a scale that was found
N['l_answers']=f'{int(o33.top.sum()):,}'; N['l_allf']=f'{int(round((o33.all_f*o33.top).sum())):,}'; N['l_open']=str(int(round((o33['cvx_?']*o33.top).sum()))); N['l_stay_n']=f'{int(round((o33.cvx_s*o33.top).sum())):,}'
i4=o33[o33.ds!='nl27k'].groupby(['ds','tp']); N['l_cs']=f'{100*i4.cvx_s.mean().mean():.1f}'; N['l_cf']=pc(i4.cvx_f.mean().mean()); N['l_csmax']=f'{100*i4.cvx_s.mean().max():.1f}'; N['l_rand']=pc(i4.all_random.mean().mean())
for k_,ds_ in GR.items(): z_=o33[o33.ds.isin(ds_)].groupby(['ds','tp']); N[k_+'_cstay']=f'{100*z_.cvx_s.mean().mean():.1f}'; N[k_+'_cfall']=pc(z_.cvx_f.mean().mean())
N['fall15x']=pc((gr['fall_1.5'].mean()/(1-gr.cert_None.mean())).mean())
T=['| Graph | Query | Queries (distinct) | Certified [95%] | Range of samples | Strictly certified | Convex: certified [95%] | Convex: strictly | Convex: falls |','|:--|:--|'+'--:|'*7]
for l_ in N['tab1'].split('\n')[2:]:
    c_=[x.strip() for x in l_.strip('|').split('|')]; d_=[k for k,v in NAME.items() if v==c_[0]][0]; T.append('| '+' | '.join(c_[:6]+c_[7:]+[pc(g33.cvx_f.mean()[(d_,c_[1])])+'%'])+' |')
N['tabL']='\n'.join(T)
gs=pd.read_json(R+'e34_graphs.json').set_index('ds'); KD=dict(junyi='graded, expert ratings',onet20k='graded, survey ratings',cn15k='confidence',ppi5k='confidence',nl27k='confidence')
T=['| Graph | Degrees are | Entities | Relations | Links | Distinct degrees | Links with degree 1 | Most common degree | Two links equal |','|:--|:--|'+'--:|'*7]
for d_ in KD: r_=gs.loc[d_]; T.append(f"| {NAME[d_]} | {KD[d_]} | {int(r_.ent):,} | {int(r_.rel)} | {int(r_.links):,} | {int(r_.levels):,} | {100*r_.one:.1f}% | {pc(r_['mode'])}% | {r_.equal:.3f} |")
N['tabG']='\n'.join(T)
# Tables 6 and S1h: degree distributions of four graphs on the links of four graphs, dealt in the order of the links' own degrees (E33) or at random (E35)
e35=pd.concat([pd.read_json(f,lines=True).assign(seed=int(f[:-6].split('_')[-2]),mp=f[:-6].split('_')[-1]) for f in sorted(glob.glob(R+'e35_*.jsonl'))],ignore_index=True)
DS=['junyi','onet20k','cn15k','ppi5k']; o4=e33[e33.ds.isin(DS)].copy(); o4['mp']=np.where(o4.mp=='own',o4.ds,o4.mp); XW={}
def shares(x,c):                        # mean over the query shapes for every graph (row) and source of the degrees (column), and 2,000 bootstrap copies
    m=np.zeros((4,4)); B=np.zeros((4,4,2000)); r=0
    for i,d in enumerate(DS):
        for j,q in enumerate(DS):
            y=x[(x.ds==d)&(x.mp==q)]; assert len(y)==(e1.ds==d).sum(); m[i,j]=100*y.groupby('tp')[c].mean().mean()
            B[i,j]=100*np.mean([boot(z,c) for _,z in y.groupby('tp')],0); v=100*y.groupby(['seed','tp'])[c].mean().groupby('seed').mean(); r=max(r,v.max()-v.min())
    return m,B,r
def parts(m):                           # shares of the sum of squares: graph (rows), source of the degrees (columns), rest
    g_=m.mean((0,1)); a_=4*((m.mean(1)-g_)**2).sum(0); b_=4*((m.mean(0)-g_)**2).sum(0); t_=((m-g_)**2).sum((0,1)); return np.array([a_,b_,t_-a_-b_])/t_
for k_,x_ in(('o',o4),('r',e35)):
    for c_ in('all_cert','all_strict'):
        XW[k_,c_]=shares(x_,c_); q_=100*parts(XW[k_,c_][0]); w_=np.quantile(100*parts(XW[k_,c_][1]),[.025,.975],axis=1)
        for i,l_ in enumerate(('graph','source','rest')): N[f'v_{k_}_{c_}_{l_}']=f'{q_[i]:.0f}% [{w_[0,i]:.0f}, {w_[1,i]:.0f}]'
        N[f'v_{k_}_{c_}_rng']=f'{XW[k_,c_][2]:.0f}'
N['top_ppi'],N['top_ppi_r']=(f"{x_[(x_.ds=='ppi5k')&(x_.mp=='ppi5k')].groupby('tp').top.mean().mean():.1f}" for x_ in(o4,e35))
def cell(k,c,i,j): m,B,_=XW[k,c]; l,h=np.quantile(B[i,j],[.025,.975]); return f'{m[i,j]:.0f}% [{l:.0f}, {h:.0f}]'
H_=['| Ties | Graph | Own degrees | Own, dealt at random | Junyi | O*NET20K | CN15k | PPI5k |','|:--|:--|'+'--:|'*6]; T=H_[:]; T2=['| Ties | Graph | Junyi | O*NET20K | CN15k | PPI5k |','|:--|:--|'+'--:|'*4]
for c_,l_ in(('all_cert','for'),('all_strict','against')):
    for i,d_ in enumerate(DS):
        T.append(f'| {l_} | {NAME[d_]} | {cell("o",c_,i,i)} | {cell("r",c_,i,i)} | '+' | '.join('own' if i==j else cell('o',c_,i,j) for j in range(4))+' |')
        T2.append(f'| {l_} | {NAME[d_]} | '+' | '.join(cell('r',c_,i,j) for j in range(4))+' |')
N['tabW']='\n'.join(T); N['tabWr']='\n'.join(T2)
if __name__=='__main__':
    for k,v in N.items(): print(k,'=',v if len(v)<60 else '\n'+v)
