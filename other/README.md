# Not part of the paper

Scripts and derived results of two pieces of work that earlier versions of the manuscript contained.

| Work | Scripts | Results |
|:--|:--|:--|
| Scales learned from human ratings (ScaleFit) | e4.py, e6.py to e8l.py, e10prep.py, e10.py, e11b.py, e16prep.py, e16.py, e19.py | e2_*, e4_* to e8_*, dev*, lam, e10_*, e11*, e16_*, e19_* |
| Path comparisons put to a simulated user (ScaleAsk) | e14.py, e15.py, e18.py, e21.py, e24.py, e30.py | e14_*, e15_*, e18_*, e21*, e24*, e30_* |
| Older runs, replaced by e1c.py, e29.py and e31.py | e1b.py | e1_*, e17_*, e20_* |

Run the scripts from `other/code` with the main scripts on the path:

```
cd other/code
PYTHONPATH=../../code python3 nums_other.py
```

`nums_other.py` computes the numbers of both pieces of work from the stored results, `figs_other.py` draws their figures. Raw data are expected in `other/data`, with the layout of `data/README.md`; a link to the main folder will do.
