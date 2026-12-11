# Data

## Sources

| Resource | How it is obtained | Licence / terms |
|---|---|---|
| **UCI Roman Urdu Data Set** (Sharf, 2017), about 20k sentences, positive / negative / neutral | downloaded by `notebooks/01_data_prep_and_baseline.ipynb` from the UCI Machine Learning Repository, <https://archive.ics.uci.edu/dataset/458/roman+urdu+data+set>, DOI 10.24432/C58325 | as stated on the UCI page |
| **RUSA-19** (Mehmood et al., 2020), about 10k sentences, three annotators | cloned by notebook 01 from <https://github.com/slab-itu/rusa_19> (`Data.zip`) | no licence file in the original repository; please obtain it from the authors' repository |
| **RUWV-NSR word-variation lexicon**, 5,219 Roman Urdu words with up to five spellings each | Mendeley Data, DOI 10.17632/v5jfhsvtmd.5; notebook 03 copies the file from <https://github.com/Danya1Malik/Roman-Urdu-Orthographic-Robustness> | CC BY 4.0 |

## Cleaning (`prep.py`, notebook 01)

| Step | UCI | RUSA-19 |
|---|---|---|
| Raw rows | 20,229 | 10,016 |
| After removing empty / unlabelled rows | 20,116 | 10,014 |
| Exact duplicates removed (one copy kept) | 651 | 349 |
| Duplicate groups with conflicting labels removed | 36 groups | 30 groups |
| Sentences also present in UCI removed | n/a | 33 |
| **Final** | **19,377** | **9,602** |

* UCI's misspelt label "Neative" is mapped to negative.
* RUSA-19 numeric codes: 1 = positive, 2 = negative, 0 = neutral (inferred from the data, confirmed with the paper);
  the label of each sentence is the majority vote of its three annotators.
* UCI is split, stratified by class with seed 42, into 70% train (13,563), 15% validation (2,907) and 15% test (2,907).
* RUSA-19 is used **only** as a cross-dataset test set, never for training or model selection.

## Files in this folder

| Path | Content |
|---|---|
| `processed/uci_train.csv`, `uci_val.csv`, `uci_test.csv` | the exact UCI splits used in all experiments (`text`, `label`) |
| `processed/lexicon_split.json` | the split of lexicon word groups into the `aug` half (used by augmentation and normalisation) and the `heldout` half (used only for testing) |
| `lexicon_validation/lexicon_check_200_combined.csv` | manual validation of 200 random word-to-variant replacements by three native speakers (anonymised as annotator_1-3), with the majority label and whether the ending filter removes the pair |

The cleaned RUSA-19 test set (`processed/rusa_target.csv`) is regenerated deterministically by notebook 01 from the
original repository, because RUSA-19 is distributed without an explicit licence. All respelled test sets are
regenerated deterministically by notebooks 03 and 04 (fixed seeds).

### Lexicon validation summary

* 88% of sampled replacements are genuine spelling variants by majority vote (94% weighted by word frequency).
* All three annotators agree on 67% of pairs; Fleiss' kappa = 0.24 (low because almost all answers are "yes").
* Most errors change grammatical form (e.g. *pahli* to *pahle*); the ending filter in `spelling.py` removes them,
  raising precision to 95% on this sample (an optimistic estimate, since the filter was designed on it).
