# Roman Urdu Sentiment Analysis under Spelling Variation and Dataset Shift

Code, data splits and results for our CS-878 Deep Learning project (NUST SEECS, Fall 2026).

We study how reliable transformer sentiment models for **Roman Urdu** are when they meet (1) text from a
different dataset and (2) spellings they have not seen, and we compare two remedies for spelling variation,
**spelling augmentation** and **spelling normalisation**, under a fair protocol where both remedies are
built from one half of a spelling lexicon and tested on spellings from the other, held-out half.

## Research questions

| | Question |
|---|---|
| **RQ1** | How well do models trained on one Roman Urdu dataset (UCI) generalise to another (RUSA-19)? |
| **RQ2** | How sensitive are the models to real spelling variation? |
| **RQ3** | Does augmentation or normalisation make models more robust, on unseen spellings and on a new dataset? |

Models: TF-IDF + logistic regression (baseline), mBERT (`bert-base-multilingual-cased`) and XLM-RoBERTa
(`xlm-roberta-base`). Transformers are trained with 3 seeds (42, 43, 44); results are mean ± std.

## Main results

Macro-F1 × 100, mean of 3 seeds. Significance: paired bootstrap (1,000 resamples) with Holm correction.

**RQ1: cross-dataset generalisation**

| Model | UCI test | RUSA-19 | Drop |
|---|---|---|---|
| TF-IDF + LR | 67.6 | 58.1 | 9.5 |
| mBERT | 63.4 ± 0.3 | 55.2 ± 0.7 | 8.2 |
| XLM-RoBERTa | 66.1 ± 1.1 | **61.0 ± 0.7** | **5.1** |

XLM-R is significantly better than mBERT (+5.8) and TF-IDF (+2.9) on RUSA-19. On UCI, TF-IDF and XLM-R
are not significantly different (p = 0.054). Most cross-dataset errors are RUSA-19 *neutral* sentences
predicted as *negative* (about one third of RUSA-19 neutrals).

**RQ2: spelling sensitivity.** Respelling every eligible word with real lexicon variants lowers macro-F1 by
3.9–5.6 (TF-IDF), 2.9–4.0 (mBERT) and 3.4–4.3 (XLM-R) points. Using only held-out spellings and the
grammatical-ending filter, all models still drop significantly (1.1–1.8 points). Spelling explains little of
the dataset gap: normalising spellings reduces RUSA-19 out-of-vocabulary words only from 10.7% to 10.0%.

**RQ3: augmentation vs normalisation** (change against standard training)

| Method | Clean text | Seen spellings | Unseen (held-out) spellings |
|---|---|---|---|
| Augmentation | n.s. | +0.9 to +1.8 (significant in 3 of 6) | n.s. |
| Normalisation | n.s. | **+1.8 to +3.0** (significant in 5 of 6) | n.s. |

Prediction flips on respelled sentences, seen spellings: standard 16–19%, augmentation 11–15%,
normalisation 1–5%. Unseen spellings: 15–18% for all three. **Both remedies only protect against spellings
contained in their lexicon; neither generalises to unseen spellings or to the new dataset.**

Full tables: [`results/`](results/). Figures: [`figures/`](figures/).

![RQ3](figures/fig3_rq3_conditions.png)

## Repository structure

```
.
├── prep.py            data loading, label harmonisation, cleaning, de-duplication, 70/15/15 split
├── baseline.py        TF-IDF (word 1-2 + char 2-5 grams) + logistic regression
├── train_tf.py        transformer fine-tuning loop (PyTorch), evaluation, saving predictions
├── spelling.py        lexicon loading, aug/held-out split, respelling, ending filter, normalisation
├── rq2_eval.py        evaluation of saved models on respelled test sets (F1, prediction flips)
├── notebooks/
│   ├── 01_data_prep_and_baseline.ipynb        data + baseline              (RQ1)  CPU
│   ├── 02_finetune_transformers.ipynb         mBERT, XLM-R, 3 seeds        (RQ1)  GPU ~2 h
│   ├── 03_spelling_robustness.ipynb           respelled test sets          (RQ2)  GPU ~30 min
│   ├── 04_augmentation_vs_normalization.ipynb 12 training runs             (RQ3)  GPU ~4 h
│   └── 05_final_analysis.ipynb                tables, figures, tests       (all)  GPU ~20 min
├── data/              data sources, licences, processed splits, lexicon validation
├── results/           final result tables (CSV)
└── figures/           figures used in the paper
```

The notebooks were run in order on Google Colab (T4 GPU) and are stored **with their outputs**, so every
number in the paper can be traced to a printed cell.

## Reproducing the results

### Option A: Google Colab (how we ran it)

1. Copy this repository into Google Drive as `MyDrive/roman_urdu_project`
   (or change `PROJECT = ...` in the first code cell of each notebook).
2. Open the notebooks in Colab **in order, 01 → 05**, and run each with *Runtime → Run all*.
   Use *Runtime → Change runtime type → T4 GPU* for notebooks 02–05 (notebook 01 runs on CPU).
3. Every notebook saves its outputs to Drive and skips work that is already finished, so it can simply be
   re-run after a disconnection.

Notebook 01 downloads the two sentiment datasets; notebook 03 downloads the spelling lexicon (see
[`data/README.md`](data/README.md)). The Python modules are also written by the notebooks themselves
(`%%writefile`), so the notebooks are self-contained.

### Option B: local machine

```bash
git clone <this-repository-url>
cd roman-urdu-spelling-robustness
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
jupyter lab   # run notebooks/01 ... 05 in order; set PROJECT to the repository path and skip the Drive cell
```

A CUDA GPU is strongly recommended for notebooks 02–05.

### Main settings

| Setting | Value |
|---|---|
| Optimiser | AdamW, lr 2e-5, weight decay 0.01 |
| Batch size / max length | 32 / 128 tokens |
| Schedule | 10% linear warm-up, then linear decay; fp16; gradient clipping 1.0 |
| Epochs | up to 10, early stopping (patience 2) on UCI validation macro-F1 |
| Seeds | 42, 43, 44 |
| Model selection | UCI validation only; RUSA-19 is used only for final testing |
| Augmentation | each epoch, 50% of training sentences respelled at 50% of eligible words (aug half only) |
| Normalisation | every aug-half spelling mapped to its group's most frequent form, in training and test text |

### Software

Python 3.12, PyTorch 2.14, Transformers 5.24, scikit-learn, pandas, matplotlib (see `requirements.txt`).

## Data

| Resource | Use | Licence |
|---|---|---|
| [UCI Roman Urdu Data Set](https://archive.ics.uci.edu/dataset/458/roman+urdu+data+set) (Sharf, 2017; DOI 10.24432/C58325) | training / validation / in-domain test | see UCI page |
| [RUSA-19](https://github.com/slab-itu/rusa_19) (Mehmood et al., 2020) | cross-dataset test only | see original repository |
| [RUWV-NSR word-variation lexicon](https://data.mendeley.com/datasets/v5jfhsvtmd/5) | spelling variants | CC BY 4.0 |

Details of cleaning, splits and what is included here: [`data/README.md`](data/README.md).

## Licence

Code: MIT licence (see [`LICENSE`](LICENSE)). Datasets remain under their original licences.

## Citation

If you use this code, please cite it as described in [`CITATION.cff`](CITATION.cff).
