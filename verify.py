"""Re-runs every check of the computer-assisted steps in the proofs. usage: python3 verify.py   (a few minutes on one core)"""
import subprocess,sys,os,gzip,shutil,time
here=os.path.dirname(os.path.abspath(__file__)); P=os.path.join(here,'proofs'); t0=time.time(); bad=0
if not os.path.exists(P+'/cert5.cnf'):
    with gzip.open(P+'/cert5.cnf.gz','rb') as a,open(P+'/cert5.cnf','wb') as b: shutil.copyfileobj(a,b)
S=[('Table S5: axioms on all triples and the violated ranking (Theorem 5b)',['t_counterexample.py'],None),
('Six relations used twice: the set F (Theorem 5b)',['t_swap_check.py',P+'/six_relations_set_F.json'],'swaps violated: 0')]
for m,f,n in(('4','four_links','4'),('2,2','two_relations_twice','2,2'),('2,2,2,2','four_relations_twice','2,2,2,2'),('5','five_links','5')):
    S+=[(f'Pattern {m}: list of minimal families is complete',['t_complete.py',m,f'{P}/families_{f}.txt'],'complete'),(f'Pattern {m}: stored refutation, checked without a solver',['t_check_rup.py',f'{P}/complete_{n}'],'all steps follow')]
S+=[('Five relations used twice: scales and refutation, checked without a solver (Supplement S5)',['t_check_rup.py',P+'/cert5','5'],'all steps follow'),
('Five links: 24 of 80 families violated (Theorem S1)',['t_criterion.py','5',P+'/families_five_links.txt'],'violated by some t-norm: 24'),
('Five links with the degree 1: 13 families left (Theorem S2)',['t_one.py',P+'/families_five_links.txt'],'links 7 families with a set 13'),
('Five links: no example on a chain with fewer than 13 elements (Supplement S4)',['t_five_chains.py','5','3,4,5,6,7,8,9,10,11,12','3600'],'NONE FOUND'),
('Cycles of Supplement S4',['t_cycles.py'],None),
('Harmonic criterion on random instances (Theorem 4)',['t_harmonic.py'],None),
('Example of Theorem 2',['t_notest.py'],None),
('One scale for all rivals, the two examples, and the example for convex generators (Proposition 1)',['t_lists.py'],'both examples confirmed'),
('Convex generators (Theorem 6)',['t_convex.py'],'hinge at 0.7: cost P 0.202 cost Q 0.2'),
('Labels for the scores of a link predictor against an exhaustive search (Section 6.3)',['t_predictor.py'],'wrong 0'),
('Labels for the scores of link predictors: two programs agree (Supplement S8)',['e38_check.py','stored'],'different 0'),
('Numbers of the paper computed from the stored results',['nums.py'],None)]
for name,cmd,want in S:
    t=time.time(); r=subprocess.run([sys.executable]+cmd,cwd=here+'/code',capture_output=True,text=True); ok=r.returncode==0 and (want is None or want in r.stdout); bad+=not ok
    print('PASS' if ok else 'FAIL',name,f'({time.time()-t:.0f} s)',flush=True)
    if not ok: print(r.stdout[-800:],r.stderr[-800:])
print('all checks passed' if not bad else f'{bad} checks failed',f'in {time.time()-t0:.0f} s'); sys.exit(bad>0)
