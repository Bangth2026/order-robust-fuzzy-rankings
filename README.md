# Which rankings survive every t-norm? Order-robust answers in fuzzy knowledge graphs

Code, derived results and proof certificates. Author: Hai Bang Truong, Saigon International University, Ho Chi Minh City, Vietnam (ORCID 0000-0001-5094-3128).

## Check the proofs

```
pip install -r requirements.txt
python3 verify.py
```

This repeats all checks of the computer-assisted steps (about four minutes on one core) and prints PASS or FAIL for each. Tested with Python 3.13 on Linux.

## Folders

- `proofs`: lists of minimal families, the set F for six relations used twice, clauses and refutations, logs of the search on chains
- `code`: all scripts; run them from this folder, they use relative paths
- `results`: derived results of all experiments; `code/nums.py` computes every number quoted in the paper from them (`python3 nums.py`, about a minute)
- `data`: where to put the public raw data
- `other`: scripts and results that are not part of this paper (learned scales, path comparisons); see `other/README.md`

The code was written and run with Claude (Anthropic), as declared in the paper.

## Scripts

| Paper | Script | Results |
|:--|:--|:--|
| Table 4, Fig. 2, Tables S1a, S1e and S1f | e1c.py, e1cq.py | e1c_*.jsonl, e1c_rej_*.json, e1cq_*.jsonl (query identifiers) |
| complete labels (falls, stays) in Table 4; degrees of other graphs or dealt at random, Tables 5, S1h, S1i and S1k | e33.py | e33_*, e35_* |
| equal degrees separated, Tables 5 and S1j (NL27k: `split`, and `nl27k` as donor for degrees dealt at random) | e33.py graph seed split | e33_*_split.jsonl |
| answers with several undominated proofs, Table S1l | e41.py | e41_* |
| scores of two link predictors, Section 6.3, Tables 6 and S8a to S8d | lp_train.py (ComplEx), lp_train_transe.py (TransE), e38.py; e40.py for step 6 on 2i | e36_train_*, e38_*, e40_* |
| shift and temperature of the logistic map (Fig. 3, Table S8e), other training seeds (Table S8f), published test queries for FB15k-237 (Tables 7, S8g and S8h) | e42.py sweep, seeds, bench (with `transe` as last argument the second predictor); lp_train.py with a seed as last argument | e42_*, e36_train_*_s1, _s2 |
| published test queries for NELL995 (Tables 7, S8h and S8i) | prep_nell.py, lp_train.py, then e43.py bench; `e43.py check fb15k237 platt p2 3` compares its labels with those of e38.py | e36_train_nell995.json, e43_* |
| 16 further samples for PPI5k, 2p (Supplement S1) | e44.py ppi5k 2p 100 201 216 | e44_ppi5k_2p.json |
| the certificate against 10 to 1,000 random scales (Section 6.2, Table S1n) | e45.py graph seed; e45.py lp name complex platt i2 100, and p2 | e45_* |
| published test queries for FB15k-237 with ComplEx in 1,000 dimensions (Table S8j) | lp_train.py fb15k237 - 1000 16 0.05 0 d1000, then e46.py | e36_train_fb15k237_d1000.json, e46_* |
| checks of these labels | e36.py is an independent program that bounds every last link and drops no proof, e38_check.py compares both; t_predictor.py compares with an exhaustive search on small graphs | e36_*.jsonl |
| certificate and score margin on all queries of the Junyi graph, Section 7 | e39.py | e39_junyi.json |
| description of the graphs, Table 3 | e34.py | e34_graphs.json |
| lower limit of 11 answers, Table S1g | e28.py | e28_* |
| certified without ties | e25.py | e25_*.jsonl |
| separate scales per relation | e31.py | e31_* |
| named and drawn t-norms, margin (Section 6.2, Supplement S7) | e29.py; with a third argument other spreads of the exponents, Table S7 | e29_*, e37_* |
| k, chains of four links, run time (Table S1b) | e13.py | e13_* |
| patterns with h >= 1 (Table S1c) | e26.py | e26_* |
| Table S1d | t_synthetic.py | synthetic.jsonl |
| example with four links on Junyi | e27.py | printed |
| agreement with a reference order (Table S2a) | e12.py, e12j.py | e12_* |
| noise in degrees (Table S6) | e32.py | e32_* |
| figures | figs.py | |

`sampler.py` is the sampling procedure of Supplement S1; e28 to e32 use it and are limited by draws, not by time. Files with `rej` in the name count the rejected draws by reason. `prep_onet.py` turns the names in O*NET20K into numbers.

Version 1.10.0 adds the comparison of the certificate with random scales (e45.py), ComplEx in 1,000 dimensions on the published test queries for FB15k-237 (e46.py; lp_train.py takes a tag for such a run), and in nums.py the averages without one of the graphs (Table S1o), the test with the correction of Holm for the 48 cells of Table S8c, and the number of critical scales of a graph. No earlier result changes. Old Table 5 of the paper is now the last part of Table 4, so Tables 6 and 7 of version 1.9.0 are Tables 5 and 6, and Table 7 is new. The numbers in the notes and in the comments of older scripts are those of their time. Version 1.9.0 was not released on its own.

Version 1.9.0 adds the published test queries for a second graph, NELL995 (prep_nell.py, e43.py), 16 further samples of one row of Table 4 (e44.py), and in nums.py the share of the draws that are kept, the counts over the four graphs of the averages and the count of the answers for which only Theorem 4 decides. No earlier result changes. Version 1.8.0 was not released on its own.

Version 1.8.0 corrects the degrees of NL27k. The released file holds the scores before the normalisation of the UKGE paper, between 0.9 and 1; fkg.py now maps them linearly to [0.1, 1], which gives the mean (0.797) and standard deviation (0.242) reported there, and rounds them to twelve digits instead of six, because with six digits 28.5% of the links had degree 1 instead of 20.7%. All results for NL27k were computed again. NL27k is not part of any average, so the means over graphs are unchanged. New are its rows for separated and for randomly dealt degrees, the published test queries with TransE and with the softmax, and the shares of intersections with one and with two relations (nums.py). Bootstrap intervals can differ by one unit in the last digit from version 1.7.0, because the random numbers are drawn in another order. Version 1.7.0 was not released on its own.

Version 1.7.0 adds the count of proofs per answer (e41.py), the family of logistic maps, two more training runs of ComplEx and the published test queries (e42.py), and paired bootstrap intervals for the MRR (nums.py). The theorems have new numbers: Theorem 5 of version 1.6.0 is now Theorem S1 of the supplement, Theorems 6 and 7 are Theorems 5 and 6, Theorem S1 is Theorem S2, Proposition 1 is Proposition S1 and Proposition 2 is Proposition 1. The notes on older versions below keep the numbers of their time. Versions 1.5.0 and 1.6.0 were not released on their own.

Version 1.6.0 adds a second link predictor, two more maps from scores to degrees, the named and drawn t-norms and the quality of the rankings on the queries of Section 6.3 (e38.py), and the count over all Junyi queries (e39.py). Propositions 2 and 3 of earlier versions of the paper are now Propositions 1 and 2; Proposition 1 has been dropped.

Version 1.5.0 adds Section 6.3 (scores of a link predictor: lp_train.py, e36.py, t_predictor.py), the separation of equal degrees (e33.py with `split`), other spreads of the drawn exponents (e29.py) and, in verify.py, the search that finds no example on chains with fewer than 13 elements.

Version 1.4.2 adds the decomposition for convex generators and without the degrees of CN15k (Table S1i, in nums.py), a check that the factor of Theorem 7(e) is the best one for the pair in its proof (t_convex.py), and figures as PDF. Everything that belongs to other work has moved to the folder `other`; all numbers of the paper are unchanged.

The releases v1.4.0 and v1.4.1 were made before these changes were merged. Both hold version 1.3.0 of the code.

Version 1.3.0 adds the degree distributions of all four graphs and the control with degrees dealt at random (e33.py with a third and fourth argument), bootstrap intervals for the exchange of degrees, the example for convex generators after Proposition 3, now 2, (t_lists.py) and the bound of Theorem 7(e) (t_convex.py). ScaleAsk has left the paper.

Version 1.2.0 adds e33, e34 and t_lists: labels that are complete for the whole list, the exchange of degree distributions between graphs, and the check of Proposition 3, now 2.

Version 1.1.0 replaces the scripts e17b, e20b, e22, e23 and the last part of e18, whose samples ended after a fixed time, by e29 to e32, and adds e28. The old files are in version 1.0.0.

The scripts e2.py, e4prep.py, e5.py, e7feat.py, e11.py and fit.py come from work on learned scales. They stay in `code` because e12.py and e12j.py (Table S2a) load parts of them.

## Checks for the theorems of "Which rankings survive every t-norm?"

| Script | Checks |
|:--|:--|
| t_lists.py | Proposition 1: the scale of the proof on all small cases, the two examples, and the example for convex generators |
| t_convex.py | Theorem 6: random comparison with the linear programme, the counterexamples and the example |
| t_harmonic.py | Theorem 4: tight families and random search for patterns up to five links |
| t_notest.py | Theorem 2: the numerical example, exponents from e^-9 to e^6 |
| t_minimal_families.py 4 4 | Theorem 5(a): the two minimal families for four links |
| t_patterns.py 3,2 11 | minimal families of a pattern, and search for a t-norm on a chain |
| t_twos.py, t_five.py | minimal families for four relations used twice (proofs/families_four_relations_twice.txt) and five links (proofs/families_five_links.txt) |
| t_cycles.py | which of these families have a cycle (Supplement S4) |
| t_criterion.py 5 proofs/families_five_links.txt | Theorem S1 applied to lists of families: 24 of 80 |
| t_complete.py 5 proofs/families_five_links.txt | the lists of minimal families are complete, exact integer check; with a prefix it writes the clauses and a refutation, checked by t_check_rup.py prefix (proofs/complete_*, results/complete.txt) |
| t_one.py proofs/families_five_links.txt | Theorem S2 (Supplement S3): the degree 1; the example there and the count 13 of 80 (results/one_example.txt, results/five_top1.txt) |
| t_five_chains.py 5 3,4,5,6,7,8,9,10,11,12 | the 80 families on chains with 3 to 12 elements: none is violated (about half a minute; logs for 9 to 12 in proofs/chain_search) |
| t_certificate.py 5 cert5, t_check_rup.py cert5 5 | certificate for Supplement S5 (proofs) and its checker, which uses no solver |
| t_swap_cegis.py 5 400 | five relations twice: no swap-free set exists (complete search, about 20 s) |
| t_swap.py 6 5, t_swap_check.py proofs/six_relations_set_F.json | six relations twice: search, and exhaustive check of the set |
| t_counterexample.py | Theorem 5(b): axioms of the 13-element t-norm and the violated ranking |
| t_chain_sat.py 5 3 3 13 | SAT search for t-norms on finite chains (links, proofs, levels, chain length); finds the example of Theorem 5(b). t_chain_sat3.py tests one family with seven or eight links |
