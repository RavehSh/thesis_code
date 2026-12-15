# Jaan's data

## Jaan_9Exp.xlsx

Data file received from Lior and Kuheli. The 7 slowest growth-rates match the Cell-Reports paper, but Glucose-Cas and EZ seem to come from somewhere else entirely and are perhaps unreliable.



Upon Conversing with Jaan he told me to ditch the EZ completely, and take the GluCas data from the 2022 paper.



## Jaan_8Exp_old

Replaced GluCas with the data from the paper. However, the published version lacks: 1. mother-daughter coupling, and 2. the Ln column (this is Skt13(DnaN-FtsN)-GluCas.txt



### STK_GlucoseCAS_ToPos8_CellCycleParameters.txt

This is the file that Jaan sent me later. It has the missing data columns, but for some reason it has more rows than the original file. I used claude to help and merge the new data into the old columns.

## Jaan_8Exp_new

Merged the data from the new file into the cells of the old file for GluCAS, and used this dataset.


# Other data used in the thesis (not tracked in git)

## alcala_data/

Mother-machine time series (one CSV per strain) from Garcia-Alcala, Kratz & Cluzel (eLife reviewed preprint 110747): flagellar reporter strains (E98KFD*), constitutive-Venus strains (MG_pPro1/4/B/C/D) and MC4100 size-filtered. Column definitions are in `alcala_data/Readme.txt`. Read by `ProteomeSim/unnecessary_genes/alcala_variance.py` (MG_pPro* files) and the scripts that import it. Download: https://doi.org/10.7910/DVN/T56JYW (Harvard Dataverse).

## Pavlou Fig. 3C.txt

Data of Fig. 3C of Pavlou et al., used for the adapted figure in the thesis. Source: https://gitlab.inria.fr/microcosme/estimationcodemicrofluidicsdata (the paper's code and data repository).
