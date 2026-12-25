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
- `results`: derived results of all experiments; `code/nums.py` computes every number quoted in the paper from them (`python3 nums.py`)
- `data`: where to put the public raw data

The code was written and run with Claude (Anthropic), as declared in the paper.

## Scripts

| Paper | Script | Results |
|:--|:--|:--|
| Table 3, Fig. 2, Table S1a | e1c.py, e1cq.py | e1c_*.jsonl, e1c_rej_*.json, e1cq_*.jsonl (query identifiers) |
| Table S1d | t_synthetic.py | synthetic.jsonl |
| example with four links on Junyi | e27.py | printed |
| certified without ties | e25.py | e25_*.jsonl |
| separate scales per relation | e23.py | e23* |
| drawn and named t-norms, margin | e17b.py, e22.py | e22* |
| k, chains of four links, run time | e13.py | e13_* |
| patterns with h >= 1 | e26.py | e26_* |
| ScaleAsk (Tables 4 and S7) | e18.py, e24.py | e18*, e24* |
| noise in degrees (Table S6) | e20b.py | e20b* |
| wrong replies, respondents who do not add costs | e18.py, e21.py | e18*, e21* |
| ScaleFit (Supplement S3) | fit.py, e10.py, e16.py, e19.py, e5.py to e12.py | e10*, e16*, e19*, e12* |

## Checks for the theorems of "Which rankings survive every t-norm?"

| Script | Checks |
|:--|:--|
| t_convex.py | Theorem 7: random comparison with the linear programme, the counterexamples and the example |
| t_harmonic.py | Theorem 4: tight families and random search for patterns up to five links |
| t_notest.py | Theorem 2: the numerical example, exponents from e^-9 to e^6 |
| t_minimal_families.py 4 4 | Theorem 6(a): the two minimal families for four links |
| t_patterns.py 3,2 11 | minimal families of a pattern, and search for a t-norm on a chain |
| t_twos.py, t_five.py | minimal families for four relations used twice (proofs/families_four_relations_twice.txt) and five links (proofs/families_five_links.txt) |
| t_cycles.py | which of these families have a cycle (Supplement S4) |
| t_criterion.py 5 proofs/families_five_links.txt | Theorem 5 applied to lists of families: 24 of 80 |
| t_complete.py 5 proofs/families_five_links.txt | the lists of minimal families are complete, exact integer check; with a prefix it writes the clauses and a refutation, checked by t_check_rup.py prefix (proofs/complete_*, results/complete.txt) |
| t_one.py proofs/families_five_links.txt | Theorem 5(b): the degree 1; example in the text and the count 13 of 80 (results/one_example.txt, results/five_top1.txt) |
| t_five_chains.py | the 80 families on chains with 9 to 12 elements (logs proofs/chain_search/chain_five_*.txt) |
| t_certificate.py 5 cert5, t_check_rup.py cert5 5 | certificate for Supplement S5 (proofs) and its checker, which uses no solver |
| t_swap_cegis.py 5 400 | five relations twice: no swap-free set exists (complete search, about 20 s) |
| t_swap.py 6 5, t_swap_check.py proofs/six_relations_set_F.json | six relations twice: search, and exhaustive check of the set |
| t_counterexample.py | Theorem 6(b): axioms of the 13-element t-norm and the violated ranking |
| t_chain_sat.py 5 3 3 13 | SAT search for t-norms on finite chains (links, proofs, levels, chain length); finds the example of Theorem 6(b). t_chain_sat3.py tests one family with seven or eight links |
