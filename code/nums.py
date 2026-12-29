import json,glob,math,re,numpy as np,pandas as pd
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
g_=np.random.default_rng(0)
# CI for E1 mean certified share, resampling queries within cells
cl=[x.cert_None.values for _,x in gr]; bb=[np.mean([g_.choice(c,len(c)).mean() for c in cl]) for _ in range(2000)]; N['cert_ci']=f"[{100*np.quantile(bb,.025):.0f}, {100*np.quantile(bb,.975):.0f}]"; g4=1-gr.cert_None.mean()-gr.fall_None.mean(); N['gap4']=f'{100*g4.mean():.1f}'; N['gap4max']=f'{100*g4.max():.1f}'
e23=pd.concat([pd.DataFrame(json.load(open(f))) for f in glob.glob(R+'e31_[!r]*.json')]); e23=e23[e23.groupby(['ds','tp']).one.transform('size')>=10]; g4=e23.groupby(['ds','tp'])[['one','sep','one_s','sep_s']].mean().mean()
for c_ in g4.index: N[f'r_{c_}']=pc(g4[c_])
N['r_n']=str(len(e23)); g5=e23.groupby(['ds','tp'])[['one','sep']].mean(); w5=(g5.one-g5.sep).idxmax(); N['r_worst']=NAME[w5[0]]+' '+w5[1]; N['r_w0']=pc(g5.sep[w5]); N['r_w1']=pc(g5.one[w5])
d22=pd.concat([pd.DataFrame(json.load(open(f))) for f in glob.glob(R+'e29_[!r]*.json')]); o22=pd.DataFrame([(p,c,m,s) for _,x in d22.iterrows() for p,c,m,s in zip(x.pr,x.c,x.mg,x.s)],columns=['p','c','m','s']); o22['bad']=o22.p<.95; o22['r']=o22.m.rank(ascending=False,method='first')
N['v_cert']=pc(o22.c.mean()); N['v_marg']=pc(o22[o22.r<=o22.c.sum()].bad.mean()); N['v_named']=pc(o22[o22.s].bad.mean()); N['v_nm']=pc(o22[o22.r<=o22.s.sum()].bad.mean()); N['v_nshare']=pc(o22.s.mean()); N['v_nu']=pc(o22[o22.s&~o22.c].bad.mean()); N['v_300']=pc((~o22[o22.p>=1].c).mean()); assert not o22[o22.c].bad.any()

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
SP={}                                   # own degrees, only equal ones separated (e33.py graph seed split)
for c_ in('all_cert','all_strict','cvx_cert','cvx_strict'):
    for i,d in enumerate(DS):
        y=e33[(e33.ds==d)&(e33.mp=='split')]; w_=e33[(e33.ds==d)&(e33.mp=='own')]; assert len(y)==len(w_)==(e1.ds==d).sum(); v=100*y.groupby(['seed','tp'])[c_].mean().groupby('seed').mean()
        SP[c_,d]=100*y.groupby('tp')[c_].mean().mean(),100*np.mean([boot(z,c_) for _,z in y.groupby('tp')],0),v.max()-v.min(),100*w_.groupby('tp')[c_].mean().mean()
assert all(abs(SP[c_+'cert',d][0]-SP[c_+'strict',d][0])<.2 for d in DS for c_ in('all_','cvx_'))      # no ties are left
sc_=lambda c,d: f'{SP[c,d][0]:.0f}% [{np.quantile(SP[c,d][1],.025):.0f}, {np.quantile(SP[c,d][1],.975):.0f}]'
for d in DS: N['own_'+d]=f"{SP['all_cert',d][3]:.0f}"; N['spl_'+d]=f"{SP['all_cert',d][0]:.0f}"; N['owns_'+d]=f"{SP['all_strict',d][3]:.0f}"; N['ownc_'+d]=f"{SP['cvx_cert',d][3]:.0f}"; N['splc_'+d]=f"{SP['cvx_cert',d][0]:.0f}"
for d in DS: N['spc_'+d]=f"{SP['cvx_cert',d][3]-SP['cvx_cert',d][0]:.0f}"
v_=[SP['all_cert',d][0] for d in DS]; N['spl_min']=f'{min(v_):.0f}'; N['spl_max']=f'{max(v_):.0f}'; N['spl_mean']=f'{np.mean(v_):.0f}'; N['own_mean']=f"{np.mean([SP['all_cert',d][3] for d in DS]):.0f}"
N['v_o_all_max_rng']=f"{max(max(XW[k_,c_][2] for k_ in 'or' for c_ in('all_cert','all_strict')),max(SP[c_,d][2] for c_ in('all_cert','all_strict') for d in DS)):.0f}"
N['tabSc']='\n'.join(['| Graph | Own degrees | Own, ties separated | Own degrees, ties against |','|:--|--:|--:|--:|']+[f"| {NAME[d]} | {SP['cvx_cert',d][3]:.0f}% | {sc_('cvx_cert',d)} | {SP['cvx_strict',d][3]:.0f}% |" for d in DS])
H_=['| Ties | Graph | Own degrees | Own, ties separated | Own, dealt at random | Junyi | O*NET20K | CN15k | PPI5k |','|:--|:--|'+'--:|'*7]; T=H_[:]; T2=['| Ties | Graph | Junyi | O*NET20K | CN15k | PPI5k |','|:--|:--|'+'--:|'*4]
for c_,l_ in(('all_cert','for'),('all_strict','against')):
    for i,d_ in enumerate(DS):
        T.append(f'| {l_} | {NAME[d_]} | {cell("o",c_,i,i)} | {sc_(c_,d_)} | {cell("r",c_,i,i)} | '+' | '.join('own' if i==j else cell('o',c_,i,j) for j in range(4))+' |')
        T2.append(f'| {l_} | {NAME[d_]} | '+' | '.join(cell('r',c_,i,j) for j in range(4))+' |')
cut_=lambda L,l: '\n'.join('|'+x.split('|',2)[2] for x in L[:2]+[y for y in L[2:] if y.startswith(f'| {l} ')]); N['tabW']=cut_(T,'for'); N['tabWs']=cut_(T,'against'); N['tabWr']='\n'.join(T2)
# Table S1i: the same decomposition for convex generators, and without the degrees of CN15k; means of the other three graphs with their own degrees and with those of CN15k
T=['| Family | Ties | Order of the links | Degrees | Graph | Rest | Degrees, without CN15k column | Graph, without CN15k column |','|:--|:--|:--|--:|--:|--:|--:|--:|']; I3=[0,1,3]
for f_,c0 in(('all scales','all_'),('convex','cvx_')):
    for c1,l_ in(('cert','for'),('strict','against')):
        for k_,x_,h_ in(('o',o4,'kept'),('r',e35,'dealt at random')):
            c_=c0+c1
            if (k_,c_) not in XW:
                XW[k_,c_]=shares(x_,c_); q_=100*parts(XW[k_,c_][0]); w_=np.quantile(100*parts(XW[k_,c_][1]),[.025,.975],axis=1)
                for i,n_ in enumerate(('graph','source','rest')): N[f'v_{k_}_{c_}_{n_}']=f'{q_[i]:.0f}% [{w_[0,i]:.0f}, {w_[1,i]:.0f}]'
            m_=XW[k_,c_][0]; s_=m_[:,I3]; t_=((s_-s_.mean())**2).sum(); N[f'x_{k_}_{c_}_source']=f'{400*((s_.mean(0)-s_.mean())**2).sum()/t_:.0f}%'; N[f'x_{k_}_{c_}_graph']=f'{300*((s_.mean(1)-s_.mean())**2).sum()/t_:.0f}%'
            N[f'own3_{k_}_{c_}']=f'{np.mean([m_[i,i] for i in I3]):.0f}'; N[f'cn3_{k_}_{c_}']=f'{np.mean([m_[i,2] for i in I3]):.0f}'
            T.append(f"| {f_} | {l_} | {h_} | {N[f'v_{k_}_{c_}_source']} | {N[f'v_{k_}_{c_}_graph']} | {N[f'v_{k_}_{c_}_rest']} | {N[f'x_{k_}_{c_}_source']} | {N[f'x_{k_}_{c_}_graph']} |")
N['tabV']='\n'.join(T)
# chains of four links without the graph that has eight queries only
z_=d13[d13.ds!='ppi5k'].groupby(['m','ds']).cert10.mean().groupby(level=0).mean(); N['k3_4']=pc(z_[4]); N['k3_2']=pc(z_[2])
# NL27k, which is left out of the averages: its own row of Table 6, and the averages with it
NL={}
for l_,x_ in(('own',e33[(e33.ds=='nl27k')&(e33.mp=='own')]),('spl',e33[(e33.ds=='nl27k')&(e33.mp=='split')]),('rnd',e35[(e35.ds=='nl27k')&(e35.mp=='nl27k')])):
    if not len(x_): continue
    assert len(x_)==(e1.ds=='nl27k').sum()
    for c_ in('all_cert','all_strict','cvx_cert','cvx_strict'):
        v_=100*np.mean([boot(z,c_) for _,z in x_.groupby('tp')],0); m_=100*x_.groupby('tp')[c_].mean().mean(); NL[l_,c_]=m_; N[f'nl_{l_}_{c_}']=f'{m_:.0f}'; N[f'nl_{l_}_{c_}_ci']=f'{m_:.0f}% [{np.quantile(v_,.025):.0f}, {np.quantile(v_,.975):.0f}]'
for c_,l_ in(('cert_None','o'),('strict','os'),('cvx','c'),('cvx_strict','cs')): v_=g[c_].mean(); assert len(v_)==18; N['five_'+l_]=pc(v_.mean())
# E37: other spreads of the exponents of the drawn t-norms (Supplement S7)
T=['| Spread of ln exponent | 95% of the exponents | Uncertified answers that leave | Answers without a certificate that pass the named t-norms and leave | Answers chosen by margin that leave |','|:--|:--|--:|--:|--:|']
for sd_ in(.35,.7,1.4):
    z_=pd.concat([pd.DataFrame(json.load(open(f))) for f in glob.glob(R+(f'e37_{sd_}_*.json' if sd_!=.7 else 'e29_[!r]*.json'))],ignore_index=True); assert len(z_)==len(e17)
    p_=np.concatenate(z_.pr); c_=np.concatenate(z_.c).astype(bool); s_=np.concatenate(z_.s).astype(bool); w_=np.concatenate([np.full(len(x),1/len(x)) for x in z_.pr]); m_=pd.Series(np.concatenate(z_.mg)).rank(ascending=False,method='first').values<=c_.sum(); assert (p_[c_]>=1).all()
    T.append(f"| {sd_} | {np.exp(-1.96*sd_):.2f} to {np.exp(1.96*sd_):.1f} | {pc(np.average(p_[~c_]<.95,weights=w_[~c_]))}% | {pc(np.average(p_[s_&~c_]<.95,weights=w_[s_&~c_]))}% | {pc((p_[m_]<.95).mean())}% |")
N['tabSD']='\n'.join(T)
# E38, E40: scores of two link predictors (Tables 7 and S8a to S8d)
e38=pd.concat([pd.read_json(f,lines=True) for f in sorted(glob.glob(R+'e38_*.jsonl'))],ignore_index=True); LN=dict(fb15k237='FB15k-237',codexm='CoDEx-M'); MN=dict(complex='ComplEx',transe='TransE'); CN=dict(sigmoid='logistic',platt='calibrated',softmax='softmax',qto='QTO')
CE=[('complex',c) for c in CN]+[('transe','platt'),('transe','softmax')]; k38=e38[e38.a.notna()].copy(); KY=['ds','model','cal','tp']
if not os.environ.get('PART'): assert (e38.groupby(KY).size()==100).all() and len(e38)==100*2*4*len(CE)
for c_ in('all_cert','all_strict','all_fall','cvx_cert','cvx_strict','cvx_fall','named','named_uncut','min','true'): k38['m_'+c_]=k38[c_].map(np.mean)
k38['m_leave']=k38.drawn.map(lambda x:np.mean(np.array(x)<.95)); k38['m_leave_cvx']=k38.drawn_cvx.map(lambda x:np.mean(np.array(x)<.95)); k38['m_none']=k38.all_cert.map(lambda x:float(sum(x)==0)); z_=k38[k38.tp=='2p']; N['s2_found']=pc(z_.m_all_fall.sum()/(1-z_.m_all_cert).sum()); w_=k38.tp.isin(['2p','2i']); k38.loc[w_,'m_all_fall']=1-k38.m_all_cert[w_]; k38['m_stay']=(1-k38.m_all_cert-k38.m_all_fall).clip(lower=0); k38['m_cstay']=1-k38.m_cvx_cert-k38.m_cvx_fall
g38=k38.groupby(KY); r38=g38[[c for c in k38 if c.startswith('m_')]].mean(); a38=r38.groupby(level=['model','cal','tp']).mean()
q38=e38[e38.quality.notna()].copy()
for i,n_ in enumerate(('prod','min','luk')): q38['mrr_'+n_]=q38.quality.map(lambda x:x[i][0]); q38['h_'+n_]=q38.quality.map(lambda x:x[i][1])
QC=['mrr_prod','mrr_min','mrr_luk','h_prod','h_min','h_luk']; rq=q38.groupby(KY)[QC].mean(); aq=rq.groupby(level=['model','cal','tp']).mean(); nq_=q38.groupby(KY).size()
T=['| Predictor | Degrees | Query | All scales | No certified answer | Convex generators | Pass seven t-norms | Leave under drawn t-norms | MRR, product | MRR, minimum |','|:--|:--|:--|'+'--:|'*7]
for m_,c_ in CE:
    for t_ in('2p','2i'):
        if (m_,c_,t_) not in a38.index: continue
        x=a38.loc[(m_,c_,t_)]; y=aq.loc[(m_,c_,t_)]; T.append(f"| {MN[m_]} | {CN[c_]} | {t_} | {pc(x.m_all_cert)}% | {pc(x.m_none)}% | {pc(x.m_cvx_cert)}% | {pc(x.m_named)}% | {pc(x.m_leave)}% | {f3(y.mrr_prod)} | {f3(y.mrr_min)} |")
N['tabLP']='\n'.join(T)
T=['| Graph | Predictor | Degrees | Query | Queries | All scales [95%] | falls | Convex [95%] | falls | Pass seven t-norms | before the cut | True in the full graph |','|:--|:--|:--|:--|'+'--:|'*8]; T2=['| Graph | Predictor | Degrees | Query | Queries | MRR, product | minimum | Łukasiewicz | Hits at 10, product | minimum | Łukasiewicz |','|:--|:--|:--|:--|'+'--:|'*7]
for d_ in LN:
    for m_,c_ in CE:
        for t_ in tp:
            i=(d_,m_,c_,t_)
            if i not in r38.index: continue
            x=g38.get_group(i); v=r38.loc[i]; a_,b_=(100*ci(x[k_]) for k_ in('m_all_cert','m_cvx_cert')); y=rq.loc[i]
            T.append(f"| {LN[d_]} | {MN[m_]} | {CN[c_]} | {t_} | {len(x)} | {pc(v.m_all_cert)}% [{a_[0]:.0f}, {a_[1]:.0f}] | {pc(v.m_all_fall)}% | {pc(v.m_cvx_cert)}% [{b_[0]:.0f}, {b_[1]:.0f}] | {pc(v.m_cvx_fall)}% | {pc(v.m_named)}% | {pc(v.m_named_uncut)}% | {pc(v.m_true)}% |")
            T2.append(f"| {LN[d_]} | {MN[m_]} | {CN[c_]} | {t_} | {nq_[i]} | "+' | '.join(f3(y[q]) for q in QC)+' |')
N['tabLPs']='\n'.join(T); N['tabLPq']='\n'.join(T2)
P3=[x for x in CE if x[1]!='qto']; mc=a38.loc[[i for i in a38.index if i[:2] in P3]]                       # the rows of Table 7 in which every link has a predicted degree
for t_ in tp: z_=mc.xs(t_,level='tp'); N['lp_'+t_]=pc(z_.m_all_cert.mean()); N['lp_none_'+t_]=pc(z_.m_none.mean()); N['lp_lo_'+t_]=pc(z_.m_all_cert.min()); N['lp_hi_'+t_]=pc(z_.m_all_cert.max()); N['lp_leave_'+t_]=pc(z_.m_leave.mean()); N['lp_named_'+t_]=pc(z_.m_named.mean())
for (m_,c_),z_ in a38.groupby(level=['model','cal']):
    for k_ in('m_all_cert','m_none','m_cvx_cert','m_named','m_leave','m_leave_cvx','m_min','m_all_fall','m_stay','m_cstay','m_all_strict','m_cvx_strict'): N[f'lp_{m_}_{c_}_{k_[2:]}']=pc(z_[k_].mean())
    N[f'ps_{m_}_{c_}']=f"{k38[(k38.model==m_)&(k38.cal==c_)&(k38.tp=='2p')].score.median():.3g}"
    y=aq.loc[(m_,c_)].mean(); [N.__setitem__(f'q_{m_}_{c_}_{k_}',f3(y[k_])) for k_ in QC]
N['cv_open']=f'{100*r38[r38.index.get_level_values(3)!="2i"].m_cstay.max():.1f}'; N['lp_stay_max']=f'{100*r38.m_stay.max():.1f}'; N['lp_stay_mean']=f'{100*r38.m_stay.mean():.1f}'
qo=e38[(e38.cal=='qto')]; N['qto_ties']=pc((qo.ones>=10).mean()); N['qto_drop']=str(int(qo.a.isna().sum())); N['qto_n']=str(len(qo)); N['lp_drop']=str(int(e38[e38.cal!='qto'].a.isna().sum())); kq=k38[k38.cal=='qto'].copy(); kq['m_ones']=[min(x.ones,len(x.a))/len(x.a) for x in kq.itertuples()]; kq['m_rest']=[(sum(x.all_cert)-min(x.ones,len(x.a)))/max(1,len(x.a)-x.ones) if x.ones<len(x.a) else np.nan for x in kq.itertuples()]     # answers of degree 1 are certified
for t_,z_ in kq.groupby('tp'):
    z_=z_.groupby('ds')[['m_all_cert','m_all_strict','m_none','m_leave','m_ones','m_rest','m_cvx_cert']].mean().mean()
    for k_,v_ in z_.items(): N[f'qto_{t_}_{k_[2:]}']=pc(v_)
for (d_,t_),z_ in qo.groupby(['ds','tp']): N[f'qto_ties_{d_}_{t_}']=pc((z_.ones>=10).mean())
x_=k38[k38.cal!='qto']; N['lp_tie_gap']=pc((x_.m_all_cert-x_.m_all_strict).groupby([x_[k] for k in KY]).mean().max()); N['lp_tie_gapc']=pc((x_.m_cvx_cert-x_.m_cvx_strict).groupby([x_[k] for k in KY]).mean().max())
z_=aq.reset_index(); N['q_win']=str(int((rq.mrr_prod>rq.mrr_min).sum())); N['q_all']=str(len(rq))
o38=pd.DataFrame([(x.model,x.cal,x.ds,x.tp,c,t,m,s,p<.95,v,1/len(x.a)) for x in k38.itertuples() for c,t,m,s,p,v in zip(x.all_cert,x.true,x.margin,x.named,x.drawn,x.cvx_cert)],columns=['model','cal','ds','tp','c','t','m','s','bad','v','w'])
N['lp_pass']=pc(o38.s.mean()); N['lp_pass_bad']=pc(o38[o38.s==1].bad.mean()); N['lp_unc_bad']=pc(o38[o38.c==0].bad.mean()); assert not o38[o38.c==1].bad.any()
T=['| Predictor | Degrees | Certified | Not certified | Largest margins, same number |','|:--|:--|--:|--:|--:|']
for m_,c_ in CE:
    x=o38[(o38.model==m_)&(o38.cal==c_)]
    if not len(x): continue
    y=x.sort_values('m',ascending=False,kind='stable')[:int(x.c.sum())]; v=[pc(x[x.c==1].t.mean()),pc(x[x.c==0].t.mean()),pc(y.t.mean())]
    for k_,u_ in zip('10m',v): N[f'lt_{m_}_{c_}_{k_}']=u_
    T.append(f'| {MN[m_]} | {CN[c_]} | '+' | '.join(u+'%' for u in v)+' |')
N['tabLT']='\n'.join(T)
for d_ in LN:
    for m_,s_ in(('complex',''),('transe','_transe')):
        f=R+f'e36_train_{d_}{s_}.json'
        if os.path.exists(f): j_=json.load(open(f)); N[f'lp_mrr_{m_}_'+d_]=f3(j_['test']['mrr']); N[f'lp_h10_{m_}_'+d_]=f3(j_['test']['hits10']); N[f'lp_ep_{m_}_'+d_]=str(j_['epochs'])
if os.path.exists(R+'e40_2i.json'): e40=pd.read_json(R+'e40_2i.json'); N['s6_n']=str(int(e40[['stays','falls','open']].sum().sum())); N['s6_stays']=str(int(e40.stays.sum())); N['s6_open']=str(int(e40.open.sum())); N['s6_max']=f'{100*e40.share_stays.max():.1f}'; N['s6_mean']=f'{100*e40.share_stays.mean():.1f}'
# E39: all queries of the Junyi graph (Section 7)
j39=pd.read_json(R+'e39_junyi.json'); z_=j39[(j39.m==2)&(j39.k==3)]; N['j_n']=str(len(z_)); N['j_dis']=str(int(z_.disagree.sum())); N['j_disp']=pc(z_.disagree.mean()); N['j_leave']=str(int(z_.leave.sum())); N['j_leavep']=pc(z_.leave.mean()); z_=j39[(j39.m==2)&(j39.k==10)]; N['j_dis10p']=pc(z_.disagree.mean()); N['j_leave10p']=pc(z_.leave.mean())
# recorded links by query shape (Section 6.3 compares them with the scores of a predictor)
for t_ in tp:
    q_=gr.cert_None.mean().xs(t_,level='tp'); N['sh_'+t_]=pc(q_.mean()); N['shs_'+t_]=pc(gr.strict.mean().xs(t_,level='tp').mean()); y=e33[(e33.mp=='split')&(e33.tp==t_)&(e33.ds!='nl27k')]; N['shd_'+t_]=pc(y.groupby('ds').all_cert.mean().mean())
# E41: how many comparisons need the harmonic criterion because the listed answer has several undominated proofs (Section 6.2, Tables 4 and S1l)
e41=pd.concat([pd.DataFrame(json.load(open(f))) for f in sorted(glob.glob(R+'e41_*.json'))],ignore_index=True); e41['p_unc']=e41.unc_many/e41.unc; e41['p_pair']=e41.pairs_many/e41.pairs; e41['p_upair']=e41.upairs_many/e41.upairs
T=['| Graph | Query | Certified, range of five samples | Listed answers with several proofs | Uncertified answers with several proofs | Pairs with a rival | Pairs without a certificate | Of these with several proofs | Largest number of proofs |','|:--|:--|'+'--:|'*7]
for d in order:
    for t_ in tp:
        x=e41[(e41.ds==d)&(e41.tp==t_)]
        if not len(x): continue
        x=x.iloc[0]; y=e1[(e1.ds==d)&(e1.tp==t_)].groupby('seed').cert_None.mean(); N[f'mp_{d}_{t_}']=pc(x.share); T.append(f"| {NAME[d].replace('*',chr(92)+'*')} | {t_} | {pc(y.min())} to {pc(y.max())}% | {pc(x.share)}% | {pc(x.p_unc)}% | {x.pairs:,} | {x.upairs:,} | {pc(x.p_upair)}% | {x.proofs} |")
N['tabMP']='\n'.join(T); y=e41[e41.ds!='nl27k']; N['mp_all']=pc(y.share.mean()); N['mp_unc']=pc(y.p_unc.mean()); N['mp_upair']=pc(y.p_upair.mean()); N['mp_pool']=pc(y.upairs_many.sum()/y.upairs.sum())
for t_ in tp: N['mp_'+t_]=pc(y[y.tp==t_].share.mean()); N['mpu_'+t_]=pc(y[y.tp==t_].p_upair.mean())
# product against minimum by MRR: differences by query, intervals that resample queries within each graph and shape (Section 6.3, Table S8c)
q38['dif']=q38.mrr_prod-q38.mrr_min; DB={}
for i,x in q38.groupby(KY): v=x.dif.values; DB[i]=v[_b.integers(0,len(v),(4000,len(v)))].mean(1)
lo_={i:np.quantile(v,.025) for i,v in DB.items()}; hi_={i:np.quantile(v,.975) for i,v in DB.items()}; N['dq_pos']=str(sum(v>0 for v in lo_.values())); N['dq_neg']=str(sum(v<0 for v in hi_.values())); N['dq_n']=str(len(DB))
for m_,c_ in CE:
    v=np.mean([DB[i] for i in DB if i[1:3]==(m_,c_)],0); z_=q38[(q38.model==m_)&(q38.cal==c_)].groupby(['ds','tp']).dif.mean().mean(); N[f'dq_{m_}_{c_}']=f"{z_:.3f} (95% CI {np.quantile(v,.025):.3f} to {np.quantile(v,.975):.3f})"
T=['| Graph | Predictor | Degrees | 2p | 3p | 2i | pi |','|:--|:--|:--|'+'--:|'*4]
for d_ in LN:
    for m_,c_ in CE: T.append(f"| {LN[d_]} | {MN[m_]} | {CN[c_]} | "+' | '.join(f"{q38[(q38.ds==d_)&(q38.model==m_)&(q38.cal==c_)&(q38.tp==t_)].dif.mean():.3f} [{lo_[d_,m_,c_,t_]:.3f}, {hi_[d_,m_,c_,t_]:.3f}]" for t_ in tp)+' |')
N['tabDQ']='\n'.join(T)
# E42: shift and temperature of the logistic map, other seeds, published queries (Section 6.3, Fig. 3, Tables S8e to S8g)
rd=lambda p: pd.concat([pd.read_json(f,lines=True) for f in sorted(glob.glob(R+p))],ignore_index=True)
if glob.glob(R+'e42_sweep_*.jsonl'):
    sw=rd('e42_sweep_*.jsonl'); sw=sw[sw.a.notna()].copy(); sw['cv']=sw.cvx_cert.map(np.mean); sw['al']=sw.all_cert.map(np.mean); SW=sw.groupby(['ds','model','tp','tau','delta']).agg(cv=('cv','mean'),al=('al','mean'),med=('score','median'),n=('cv','size')).reset_index()
    T=['| Query | Predictor | τ | Shift | Median degree, FB15k-237 | Convex | Median degree, CoDEx-M | Convex |','|:--|:--|--:|--:|--:|--:|--:|--:|']; pr=lambda x: f'{x:.2g}' if x<.1 else f'{x:.2f}' if x<.995 else f'1 − {1-x:.1g}'
    for (t_,m_,ta,de),x in SW.groupby(['tp','model','tau','delta']):
        x=x.set_index('ds'); T.append(f"| {t_} | {MN[m_]} | {ta:g} | {de:g} | "+' | '.join(f"{pr(x.med[d_])} | {pc(x.cv[d_])}%" for d_ in LN)+' |')
        N[f'sw_{t_}_{m_}_{ta:g}_{de:g}']=pc(x.cv.mean()); N[f'swm_{t_}_{m_}_{ta:g}_{de:g}']=pr(x.med.mean())
    N['tabSW']='\n'.join(T)
    lg=lambda v: np.log(v/(1-v)); gp=[]                                    # distance of the two predictors at equal median degree, by linear interpolation on the logit scale
    for i,x in SW[SW.tau==1].groupby(['ds','tp']):
        a_,b_=(x[x.model==m_].sort_values('med') for m_ in('complex','transe')); u=np.linspace(max(lg(a_.med.min()),lg(b_.med.min())),min(lg(a_.med.max()),lg(b_.med.max())),400); gp.append(np.abs(np.interp(u,lg(a_.med),a_.cv)-np.interp(u,lg(b_.med),b_.cv)).max())
    N['sw_gap']=f'{100*max(gp):.0f}'; x=SW[SW.tau==1].groupby(['ds','tp','model']).cv.agg(lambda v:v.max()-v.min()); N['sw_mv_lo']=pc(x.min()); N['sw_mv_hi']=pc(x.max())
if glob.glob(R+'e42_seed*.jsonl'):
    se=rd('e42_seed*.jsonl'); se=se[se.a.notna()].copy()
    for k_ in('all_cert','cvx_cert'): se[k_]=se[k_].map(np.mean)
    se['none']=(se.all_cert==0).astype(float); se['two']=se.fronts.map(lambda x:np.mean(np.array(x)>1)); se['med_f']=se.fronts.map(np.median); S_=se.groupby(['tp','ds','seed'])[['all_cert','none','cvx_cert','two']].mean()
    old=k38[(k38.model=='complex')&(k38.cal=='platt')]; x=se[se.seed==0].merge(old[['ds','tp','q','m_all_cert','m_cvx_cert']],on=['ds','tp','q']); assert len(x)==(se.seed==0).sum() and np.allclose(x.all_cert,x.m_all_cert) and np.allclose(x.cvx_cert,x.m_cvx_cert)          # seed 0 repeats e38.py
    T=['| Query | Graph | Seed | MRR on test links | All scales | No certified answer | Convex generators | Listed answers with several proofs |','|:--|:--|--:|--:|--:|--:|--:|--:|']
    for (t_,d_,s_),x in S_.iterrows(): mr=json.load(open(R+f"e36_train_{d_}{'_s'+str(s_) if s_ else ''}.json"))['test']['mrr']; T.append(f"| {t_} | {LN[d_]} | {s_} | {f3(mr)} | {pc(x.all_cert)}% | {pc(x.none)}% | {pc(x.cvx_cert)}% | {pc(x.two)}% |")
    N['tabSE']='\n'.join(T); z_=S_.groupby(['tp','seed']).mean()
    for t_ in('2i','2p'):
        for k_ in('all_cert','cvx_cert'): v=z_.loc[t_][k_]; N[f'se_{t_}_{k_}_lo']=pc(v.min()); N[f'se_{t_}_{k_}_hi']=pc(v.max())
        N[f'se_{t_}_two']=pc(z_.loc[t_].two.mean())
    x=se.groupby(['tp','ds','seed']).all_cert.mean().unstack(); N['se_spread']=f'{100*(x.max(axis=1)-x.min(axis=1)).max():.0f}'
    x=se[se.tp=='2p']; N['fr_med']=f'{np.median(np.concatenate(list(x.fronts))):.0f}'; N['fr_max']=str(int(max(map(max,x.fronts))))
if glob.glob(R+'e42_bench_*.jsonl'):
    be=rd('e42_bench_*.jsonl'); be['model']=be.model.fillna('complex') if 'model' in be else 'complex'; B2=be; be=be[(be.model=='complex')&be.cal.isin(['platt','qto'])]; N['be_drop']=str(int(be.a.isna().sum())); N['be_n']=str(len(be)); T=['| Degrees | Query | Queries | All scales [95%] | Ties against | No certified answer | Convex [95%] | Pass seven t-norms | Leave under drawn t-norms | MRR, product | MRR, minimum | Difference [95%] |','|:--|:--|'+'--:|'*10]
    for c_ in('platt','qto'):
        for t_ in tp:
            z_=be[(be.cal==c_)&(be.tp==t_)]; x=z_[z_.a.notna()]
            if not len(x): continue
            m={k_:x[k_].map(np.mean) for k_ in('all_cert','all_strict','cvx_cert','named')}; a_,b_=(100*ci(m[k_]) for k_ in('all_cert','cvx_cert')); q=z_[z_.quality.notna()].quality; d=q.map(lambda v:v[0][0]-v[1][0]); dd=ci(d)
            N[f'be_{c_}_{t_}']=pc(m['all_cert'].mean()); N[f'be_{c_}_{t_}_ci']=f'{a_[0]:.0f} to {a_[1]:.0f}'; N[f'bes_{c_}_{t_}']=pc(m['all_strict'].mean()); N[f'ben_{c_}_{t_}']=pc((m['all_cert']==0).mean()); N[f'bec_{c_}_{t_}']=pc(m['cvx_cert'].mean())
            T.append(f"| {CN[c_]} | {t_} | {len(x)} | {pc(m['all_cert'].mean())}% [{a_[0]:.0f}, {a_[1]:.0f}] | {pc(m['all_strict'].mean())}% | {pc((m['all_cert']==0).mean())}% | {pc(m['cvx_cert'].mean())}% [{b_[0]:.0f}, {b_[1]:.0f}] | {pc(m['named'].mean())}% | {pc(x.drawn.map(lambda v:np.mean(np.array(v)<.95)).mean())}% | {f3(q.map(lambda v:v[0][0]).mean())} | {f3(q.map(lambda v:v[1][0]).mean())} | {d.mean():.3f} [{dd[0]:.3f}, {dd[1]:.3f}] |")
    N['tabBE']='\n'.join(T)
    z_=[pc(be[(be.cal=='qto')&(be.tp==t_)&be.a.notna()].all_cert.map(np.mean).mean()) for t_ in tp]; w_=[pc(be[(be.cal=='qto')&(be.tp==t_)&be.a.notna()].all_strict.map(np.mean).mean()) for t_ in tp]; N['be_q_lo'],N['be_q_hi'],N['bes_q_lo'],N['bes_q_hi']=min(z_,key=float),max(z_,key=float),min(w_,key=float),max(w_,key=float); N['be_q_drop']=str(int(be[be.cal=='qto'].a.isna().sum()))
    for t_ in tp: N['lpg_fb15k237_'+t_]=pc(k38[(k38.model=='complex')&(k38.cal=='platt')&(k38.ds=='fb15k237')&(k38.tp==t_)].m_all_cert.mean())
    # the same published queries for the other predictor and for the softmax (Table S8g, second part)
    T=['| Predictor | Degrees | Query | Queries | All scales [95%] | No certified answer | Convex [95%] | Pass seven t-norms | Leave under drawn t-norms | MRR, product | MRR, minimum | Difference [95%] |','|:--|:--|:--|'+'--:|'*9]; N['be_drop2']=str(int(B2[(B2.model=='transe')|(B2.cal=='softmax')].a.isna().sum()))
    same=lambda q: (lambda v:v[1]==v[3])(re.findall(r'\d+',q))
    for m_,c_ in(('transe','platt'),('complex','softmax'),('transe','softmax')):
        for t_ in tp:
            z_=B2[(B2.model==m_)&(B2.cal==c_)&(B2.tp==t_)]; x=z_[z_.a.notna()]
            if not len(x): continue
            assert len(z_)==100; m={k_:x[k_].map(np.mean) for k_ in('all_cert','cvx_cert','named')}; a_,b_=(100*ci(m[k_]) for k_ in('all_cert','cvx_cert')); q=z_[z_.quality.notna()].quality; d=q.map(lambda v:v[0][0]-v[1][0]); dd=ci(d); k_=f'{m_}_{c_}_{t_}'
            N['b2_'+k_]=pc(m['all_cert'].mean()); N[f'b2_{k_}_ci']=f'{a_[0]:.0f} to {a_[1]:.0f}'; N[f'b2o_{k_}']=pc(k38[(k38.model==m_)&(k38.cal==c_)&(k38.ds=='fb15k237')&(k38.tp==t_)].m_all_cert.mean())
            T.append(f"| {MN[m_]} | {CN[c_]} | {t_} | {len(x)} | {pc(m['all_cert'].mean())}% [{a_[0]:.0f}, {a_[1]:.0f}] | {pc((m['all_cert']==0).mean())}% | {pc(m['cvx_cert'].mean())}% [{b_[0]:.0f}, {b_[1]:.0f}] | {pc(m['named'].mean())}% | {pc(x.drawn.map(lambda v:np.mean(np.array(v)<.95)).mean())}% | {f3(q.map(lambda v:v[0][0]).mean())} | {f3(q.map(lambda v:v[1][0]).mean())} | {d.mean():.3f} [{dd[0]:.3f}, {dd[1]:.3f}] |")
    N['tabB2']='\n'.join(T)
    # shares for intersections by whether both links have the same relation, for every predictor and map in which all links have a predicted degree
    T=['| Predictor | Degrees | Own queries, same relation | Own queries, two relations | Published, same relation | Published, two relations |','|:--|:--|'+'--:|'*4]; VS=[]; VT=[]
    for m_,c_ in P3:
        o_=k38[(k38.model==m_)&(k38.cal==c_)&(k38.tp=='2i')]; p_=B2[(B2.model==m_)&(B2.cal==c_)&(B2.tp=='2i')&B2.a.notna()]; e_=o_.q.map(same); r_=[o_.m_all_cert[e_].mean(),o_.m_all_cert[~e_].mean()]
        if len(p_): e_=p_.q.map(same); v_=p_.all_cert.map(np.mean); r_+=[v_[e_].mean(),v_[~e_].mean()]
        VS+=r_[0::2]; VT+=r_[1::2]; T.append(f'| {MN[m_]} | {CN[c_]} | '+' | '.join(pc(v)+'%' for v in r_)+' | n/a | n/a'*(len(r_)==2)+' |')
    N['tabSR']='\n'.join(T); N['sr_same_lo'],N['sr_same_hi'],N['sr_two_lo'],N['sr_two_hi']=pc(min(VS)),pc(max(VS)),pc(min(VT)),pc(max(VT))
    x=k38[(k38.model=='complex')&(k38.cal=='platt')&(k38.tp=='2i')]; e_=x.q.map(same); N['sr_own_share']=pc(e_.mean())
    # intersections with the same relation in both links: our queries for FB15k-237 against the published ones, calibrated degrees
    same=lambda q: (lambda v:v[1]==v[3])(re.findall(r'\d+',q)); x=k38[(k38.model=='complex')&(k38.cal=='platt')&(k38.ds=='fb15k237')&(k38.tp=='2i')]; y=be[(be.cal=='platt')&(be.tp=='2i')&be.a.notna()]
    for n_,q_,v_ in(('own',x.q,x.m_all_cert),('pub',y.q,y.all_cert.map(np.mean))): e_=q_.map(same); N['rr_'+n_]=pc(e_.mean()); N[f'rr_{n_}_same']=pc(v_[e_].mean()); N[f'rr_{n_}_two']=pc(v_[~e_].mean())
# E43: the published queries for NELL995 (Tables S8h and S8i); E44: further samples for one row of Table 4; share of the draws that are kept (Table 4)
if glob.glob(R+'e43_nell995_*.jsonl'):
    B3=rd('e43_nell995_*.jsonl'); N['ne_drop']=str(int(B3.a.isna().sum())); N['ne_n']=str(len(B3)); tr_={m_:json.load(open(R+f'e36_train_nell995{x_}.json'))['test'] for m_,x_ in(('complex',''),('transe','_transe')) if os.path.exists(R+f'e36_train_nell995{x_}.json')}
    for m_ in tr_: N['ne_mrr_'+m_]=f3(tr_[m_]['mrr']); N['ne_h10_'+m_]=f3(tr_[m_]['hits10'])
    T=['| Predictor | Degrees | Query | Queries | All scales [95%] | Ties against | No certified answer | Convex [95%] | Pass seven t-norms | Leave under drawn t-norms | MRR, product | MRR, minimum | Difference [95%] |','|:--|:--|:--|'+'--:|'*10]; V2=[]; SN=[]; TN=[]
    for m_,c_ in(('complex','platt'),('transe','platt'),('complex','softmax'),('transe','softmax')):
        for t_ in tp:
            z_=B3[(B3.model==m_)&(B3.cal==c_)&(B3.tp==t_)]; x=z_[z_.a.notna()]
            if not len(x): continue
            assert len(z_)==100; m={k_:x[k_].map(np.mean) for k_ in('all_cert','all_strict','cvx_cert','named')}; a_,b_=(100*ci(m[k_]) for k_ in('all_cert','cvx_cert')); q=z_[z_.quality.notna()].quality; d=q.map(lambda v:v[0][0]-v[1][0]); dd=ci(d); k_=f'{m_}_{c_}_{t_}'
            N['ne_'+k_]=pc(m['all_cert'].mean()); N[f'ne_{k_}_ci']=f'{a_[0]:.0f} to {a_[1]:.0f}'; N['nes_'+k_]=pc(m['all_strict'].mean()); N['nen_'+k_]=pc((m['all_cert']==0).mean()); N['nec_'+k_]=pc(m['cvx_cert'].mean()); N['neq_'+k_]=f'{d.mean():.3f} [{dd[0]:.3f}, {dd[1]:.3f}]'
            T.append(f"| {MN[m_]} | {CN[c_]} | {t_} | {len(x)} | {pc(m['all_cert'].mean())}% [{a_[0]:.0f}, {a_[1]:.0f}] | {pc(m['all_strict'].mean())}% | {pc((m['all_cert']==0).mean())}% | {pc(m['cvx_cert'].mean())}% [{b_[0]:.0f}, {b_[1]:.0f}] | {pc(m['named'].mean())}% | {pc(x.drawn.map(lambda v:np.mean(np.array(v)<.95)).mean())}% | {f3(q.map(lambda v:v[0][0]).mean())} | {f3(q.map(lambda v:v[1][0]).mean())} | {N['neq_'+k_]} |")
            if t_=='2i':
                e_=x.q.map(same); N['ner_'+k_+'_same']=pc(m['all_cert'][e_].mean()); N['ner_'+k_+'_two']=pc(m['all_cert'][~e_].mean()); N['ner_share']=pc(z_.q.map(same).mean())
    N['tabNE']='\n'.join(T)
    x=N['tabSR'].split('\n'); x[0]+=' NELL995, same relation | NELL995, two relations |'; x[1]+='--:|--:|'
    for i,(m_,c_) in enumerate(P3): k_=f'ner_{m_}_{c_}_2i'; x[i+2]+=(f" {N[k_+'_same']}% | {N[k_+'_two']}% |" if k_+'_same' in N else ' n/a | n/a |')
    N['tabSR2']='\n'.join(x)
e44=json.load(open(R+'e44_ppi5k_2p.json')); v_=np.array([x['cert'] for x in e44]); assert all(x['queries']==100 for x in e44); N['e44_n']=str(len(v_)); N['e44_mean']=pc(v_.mean()); N['e44_sd']=f'{100*v_.std(ddof=1):.0f}'; N['e44_lo']=pc(v_.min()); N['e44_hi']=pc(v_.max())
x=e1[(e1.ds=='ppi5k')&(e1.tp=='2p')]; v_=x.sort_values('seed',kind='stable').cert_None.values.reshape(5,-1); r_=np.random.default_rng(44); w_=np.array([np.ptp(r_.permutation(v_.ravel()).reshape(5,-1).mean(1)) for _ in range(10000)]); N['e44_p']=f'{np.mean(w_>=np.ptp(v_.mean(1))-1e-12):.3f}'
kp=(rj.got/rj.tries).drop('nl27k'); kp=kp[kp.index.isin(gr.groups)]; pk=lambda v: f'{100*v:.0f}%' if v>=.1 else f'{100*v:.2g}%'
for (d_,t_),v in kp.items(): N[f'kp_{d_}_{t_}']=pk(v)
w_=kp>.1; N['kp_few']=str(int((~w_).sum())); N['kp_many']=str(int(w_.sum())); N['kp_min']=pc(kp[w_].min()); N['kp_low']=f'{100*kp[~w_].max():.0f}'
for c_,l_ in(('cert_None','o'),('strict','os'),('cvx','c'),('cvx_strict','cs')): N['kp_'+l_]=pc(gr[c_].mean()[w_].mean())
# numbers of Section 6.2 on the four graphs of the averages
i4=o33[o33.ds!='nl27k']; q_=lambda c: f'{int(round((i4[c]*i4.top).sum())):,}'
N['f4_ans']=f'{int(i4.top.sum()):,}'; N['f4_cert']=q_('all_cert'); N['f4_fall']=q_('all_f'); N['f4_rand']=q_('all_random'); N['f4_rs']=pc((i4.all_random*i4.top).sum()/(i4.all_f*i4.top).sum()); N['f4_open']=q_('cvx_?')
# chains of two predicted links: uncertified answers for which no scale was found, and their number of proofs (three training runs of ComplEx)
x=k38[(k38.tp=='2p')&k38.a.notna()]; a_,f_=(np.concatenate(x[k_].tolist())>0 for k_ in('all_cert','all_fall')); N['th_miss']=pc((~a_&~f_).sum()/(~a_).sum()); N['th_n']=f'{(~a_).sum():,}'
x=se[se.tp=='2p']; a_,f_=(np.concatenate(x_.tolist())>0 for x_ in(rd('e42_seed*_2p.jsonl').pipe(lambda y:y[y.a.notna()]).all_cert,rd('e42_seed*_2p.jsonl').pipe(lambda y:y[y.a.notna()]).all_fall)); u_=~a_&~f_; w_=np.concatenate(x.fronts.tolist())>1; N['th_u']=str(int(u_.sum())); N['th_f']=f'{int((~a_).sum()):,}'; N['th_u2']=str(int((u_&w_).sum()))
# E45: the certificate against random scales (Section 6.2, Table S1n)
e45=pd.concat([pd.read_json(f,lines=True) for f in sorted(glob.glob(R+'e45_[!l]*.jsonl'))],ignore_index=True); assert len(e45)==len(z4) and e45.top.sum()==i4.top.sum() and f'{e45.cert.sum():,}'==N['f4_cert']
if glob.glob(R+'e45_lp_*.jsonl'):
    l45=rd('e45_lp_*.jsonl'); l45['ds']=l45.ds.map(lambda d:'predicted'); e45=pd.concat([e45,l45.assign(ds='predicted links, '+l45.tp)],ignore_index=True)
SS=(10,50,200,1000); T=['| Links | Listed answers | Certified | '+' | '.join(f'Wrong, {s:,} scales' for s in SS)+' |','|:--|'+'--:|'*6]; rows_=[(NAME.get(d,d),e45[e45.ds==d]) for d in ('junyi','onet20k','cn15k','ppi5k')]+[('Four graphs',e45[e45.ds.isin(DS)])]+[(d[0].upper()+d[1:],e45[e45.ds==d]) for d in sorted(set(e45.ds)-set(DS))]
for l_,x in rows_:
    a_=np.array(x.surv.tolist()).sum(0); c_=x.cert.sum(); T.append(f"| {l_} | {x.top.sum():,} | {c_:,} | "+' | '.join(f'{v-c_:,} ({100*(v-c_)/v:.1f}%)' for v in a_)+' |')
    for s_,v in zip(SS,a_): k_='rs_'+l_.replace(', ','_').replace(' ','_')+f'_{s_}'; N[k_]=f'{v-c_:,}'; N[k_+'_p']=f'{100*(v-c_)/v:.1f}'; N[k_+'_a']=f'{100*(v-c_)/x.top.sum():.1f}'; N[k_+'_s']=f'{v:,}'
N['tabRS']='\n'.join(T); x=e45[e45.ds.isin(DS)]; N['rs_tc']=f'{1000*x.t_cert.mean():.2f}'; N['rs_t200']=f'{1000*x.t_200.mean():.0f}'; N['rs_ratio']=f'{x.t_200.sum()/x.t_cert.sum():.0f}'
# the averages of Table 4 without one graph, and with equal weight for each graph (Table S1o)
T=['| Mean over | All scales | All scales, ties against | Convex | Convex, ties against |','|:--|'+'--:|'*4]; m_=gr[['cert_None','strict','cvx','cvx_strict']].mean(); g_=m_.index.get_level_values(0)
for l_,v in [('14 combinations, as in the paper',m_.mean())]+[('without '+NAME[d],m_[g_!=d].mean()) for d in DS]+[('four graphs, equal weight for each',m_.groupby(level=0).mean().mean())]+[('only '+NAME[d],m_[g_==d].mean()) for d in DS]: T.append(f'| {l_} | '+' | '.join(pc(z)+'%' for z in v)+' |')
N['tabSens']='\n'.join(T); v=[m_[g_!=d].mean() for d in DS]; N['sn_lo']=pc(min(z.cert_None for z in v)); N['sn_hi']=pc(max(z.cert_None for z in v)); N['sns_lo']=pc(min(z.strict for z in v)); N['sns_hi']=pc(max(z.strict for z in v))
bb=np.mean([boot(x,'cert_None') for _,x in gr],0); N['all_o_ci']=f'[{100*np.quantile(bb,.025):.0f}, {100*np.quantile(bb,.975):.0f}]'; bb=np.mean([boot(x,'cvx') for _,x in gr],0); N['all_c_ci']=f'[{100*np.quantile(bb,.025):.0f}, {100*np.quantile(bb,.975):.0f}]'
# product against minimum: Wilcoxon signed-rank test in each of the 48 cells of Table S8c, with the correction of Holm
from scipy.stats import wilcoxon
p_=sorted((wilcoxon(x.dif).pvalue if (x.dif!=0).any() else 1.,x.dif.mean()) for _,x in q38.groupby(KY)); h_=np.maximum.accumulate([p*(len(p_)-i) for i,(p,_) in enumerate(p_)]); N['holm']=str(int((h_<.05).sum())); assert all(d>0 for (p,d),h in zip(p_,h_) if h<.05)
# number of critical scales for all rival proofs with m links on a graph (Section 4.2)
for d in DS:
    for m in(2,3): N[f'crit_{d}_{m}']=f'{math.comb(int(gs.loc[d].levels)+m-1,m):,}'
# E46: published queries for FB15k-237 with ComplEx in 1,000 dimensions (Table S8j)
if glob.glob(R+'e46_*.jsonl'):
    e46=rd('e46_*.jsonl'); j_=json.load(open(R+'e36_train_fb15k237_d1000.json')); N['lg_mrr']=f3(j_['test']['mrr']); N['lg_h10']=f3(j_['test']['hits10']); N['lg_ep']=str(j_['epochs']); PUB=dict(zip(tp,(.116,.080,.312,.212)))   # CQD-Beam: Table 2 of Arakelyan et al. (2023)
    T=['| Degrees | Query | Dimensions | All scales [95%] | No certified answer | Convex [95%] | Pass seven t-norms | Leave under drawn t-norms | MRR, product | MRR, minimum | MRR of CQD-Beam |','|:--|:--|'+'--:|'*9]
    for c_ in('platt','softmax'):
        for t_ in tp:
            for w_,y in((128,B2[(B2.model=='complex')&(B2.cal==c_)&(B2.tp==t_)]),(1000,e46[(e46.cal==c_)&(e46.tp==t_)])):
                if not len(y) or not len(e46[(e46.cal==c_)&(e46.tp==t_)]): continue
                assert len(y)==100 and y.a.notna().all(); m={k_:y[k_].map(np.mean) for k_ in('all_cert','all_strict','cvx_cert','named')}; a_,b_=(100*ci(m[k_]) for k_ in('all_cert','cvx_cert')); q=y[y.quality.notna()].quality
                if w_==1000: k_=f'lg_{c_}_{t_}'; N[k_]=pc(m['all_cert'].mean()); N[k_+'_ci']=f'{a_[0]:.0f} to {a_[1]:.0f}'; N[k_+'_none']=pc((m['all_cert']==0).mean()); N[k_+'_cvx']=pc(m['cvx_cert'].mean()); N[k_+'_mrr']=f3(q.map(lambda v:v[0][0]).mean()); N[k_+'_strict']=pc(m['all_strict'].mean())
                T.append(f"| {CN[c_]} | {t_} | {w_:,} | {pc(m['all_cert'].mean())}% [{a_[0]:.0f}, {a_[1]:.0f}] | {pc((m['all_cert']==0).mean())}% | {pc(m['cvx_cert'].mean())}% [{b_[0]:.0f}, {b_[1]:.0f}] | {pc(m['named'].mean())}% | {pc(y.drawn.map(lambda v:np.mean(np.array(v)<.95)).mean())}% | {f3(q.map(lambda v:v[0][0]).mean())} | {f3(q.map(lambda v:v[1][0]).mean())} | {f3(PUB[t_])} |")
    N['tabLG']='\n'.join(T)
if __name__=='__main__':
    for k,v in N.items(): print(k,'=',v if len(v)<60 else '\n'+v)
