# Data

The raw graphs and ratings are public and are not redistributed here. Place them as follows.

| Folder | Source |
|:--|:--|
| `ukge/data/{cn15k,nl27k,ppi5k}/data.tsv` | UKGE release, link to a zip file in the README of https://github.com/stasl0217/UKGE |
| `onet/{train,val,test}.tsv` | O*NET20K, released with FocusE (Pai and Costabello, IJCAI 2021), https://ndownloader.figshare.com/files/66192209 (three files with names as strings); then run `python3 prep_onet.py folder` in `code` |
| `jy/relationship_annotation_{training,testing}.csv` | Junyi exercise annotations (Chang et al., EDM 2015). The file may come unsplit; all rows are used, so any split into two files gives the same graph |

The scripts for human ratings (Table S2a) also need ConceptNet 5.7, Numberbatch and the seven word rating sets named in the paper.
