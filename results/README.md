# Results

All numbers below are printed by `notebooks/05_final_analysis.ipynb`. The same tables are saved as CSV files by
that notebook in `results/final/` (copy them here from your Drive project folder:
`all_scores.csv`, `table_main.csv`, `table_per_class.csv`, `table_flips.csv`, `table_confusions.csv`,
`significance_rq1_rq2.csv`, `significance_rq3.csv`, `errors_spelling.csv`, `errors_cross_dataset.csv`).

Test sets: `clean` = original text; `seen_r100` = every eligible word respelled with spellings from the
lexicon half used by the remedies; `unseen_r50` / `unseen_r100` = 50% / 100% of eligible words respelled with
the held-out half. TF-IDF is deterministic (std 0).

## Macro-F1 x 100 (mean ± std over seeds 42, 43, 44)

```
set                                clean   seen_r100  unseen_r50 unseen_r100
uci_test    tfidf standard    67.6 ± 0.0  65.0 ± 0.0  66.6 ± 0.0  66.1 ± 0.0
                  augmented   68.4 ± 0.0  66.5 ± 0.0  66.9 ± 0.0  66.0 ± 0.0
                  normalized  67.0 ± 0.0  66.9 ± 0.0  66.3 ± 0.0  65.5 ± 0.0
            mbert standard    63.4 ± 0.3  60.6 ± 0.6  62.6 ± 0.9  61.6 ± 0.7
                  augmented   63.6 ± 0.4  62.1 ± 0.3  63.2 ± 0.2  62.3 ± 0.8
                  normalized  63.2 ± 0.2  63.5 ± 0.1  62.7 ± 0.1  61.9 ± 0.6
            xlmr  standard    66.1 ± 1.1  64.0 ± 0.6  65.8 ± 0.7  64.8 ± 0.7
                  augmented   66.3 ± 0.2  65.0 ± 0.4  65.8 ± 0.7  64.8 ± 0.5
                  normalized  65.8 ± 0.1  65.8 ± 0.2  65.5 ± 0.3  64.4 ± 0.3
rusa_target tfidf standard    58.1 ± 0.0  56.0 ± 0.0  57.1 ± 0.0  56.4 ± 0.0
                  augmented   58.6 ± 0.0  57.7 ± 0.0  57.6 ± 0.0  56.9 ± 0.0
                  normalized  58.5 ± 0.0  58.5 ± 0.0  57.6 ± 0.0  56.7 ± 0.0
            mbert standard    55.2 ± 0.7  53.4 ± 0.2  54.8 ± 0.5  54.2 ± 0.3
                  augmented   55.1 ± 0.6  54.3 ± 0.5  54.5 ± 0.7  54.2 ± 0.7
                  normalized  55.1 ± 1.3  55.3 ± 1.2  54.7 ± 1.2  53.9 ± 1.2
            xlmr  standard    61.0 ± 0.7  59.0 ± 1.0  60.4 ± 0.6  59.9 ± 0.6
                  augmented   60.6 ± 0.6  59.9 ± 0.9  59.9 ± 0.5  59.7 ± 0.7
                  normalized  61.0 ± 0.9  60.9 ± 1.0  60.3 ± 0.7  59.5 ± 0.6
```

## Per-class F1 x 100, standard models, clean text

```
      f1_negative           f1_neutral          f1_positive         
test  rusa_target uci_test rusa_target uci_test rusa_target uci_test
model                                                               
mbert        54.0     58.5        47.4     68.2        64.3     63.6
tfidf        57.7     64.2        49.5     70.9        67.1     67.8
xlmr         60.6     61.7        51.6     71.1        70.8     65.5
```

## Significance: RQ1 and RQ2 (paired bootstrap, 1,000 resamples, Holm-corrected)

```
   question         test                   comparison  diff  ci_low  ci_high  \
0       RQ1  rusa_target        XLM-R - mBERT (clean)  5.76    4.96     6.57   
1       RQ1  rusa_target       XLM-R - TF-IDF (clean)  2.92    1.95     3.86   
2       RQ1  rusa_target       mBERT - TF-IDF (clean) -2.84   -3.74    -1.93   
3       RQ1     uci_test        XLM-R - mBERT (clean)  2.69    1.27     4.08   
4       RQ1     uci_test       XLM-R - TF-IDF (clean) -1.50   -3.15     0.05   
5       RQ1     uci_test       mBERT - TF-IDF (clean) -4.19   -5.72    -2.65   
6       RQ2     uci_test  TF-IDF: unseen_r100 - clean -1.53   -2.79    -0.35   
7       RQ2     uci_test   mBERT: unseen_r100 - clean -1.80   -2.65    -0.85   
8       RQ2     uci_test   XLM-R: unseen_r100 - clean -1.28   -2.17    -0.38   
9       RQ2  rusa_target  TF-IDF: unseen_r100 - clean -1.69   -2.37    -1.01   
10      RQ2  rusa_target   mBERT: unseen_r100 - clean -1.05   -1.53    -0.58   
11      RQ2  rusa_target   XLM-R: unseen_r100 - clean -1.07   -1.55    -0.61   

        p  p_holm significant  
0   0.000   0.000         yes  
1   0.000   0.000         yes  
2   0.000   0.000         yes  
3   0.000   0.000         yes  
4   0.054   0.054          no  
5   0.000   0.000         yes  
6   0.004   0.012         yes  
7   0.000   0.000         yes  
8   0.010   0.020         yes  
9   0.000   0.000         yes  
10  0.000   0.000         yes  
11  0.000   0.000         yes
```

## Significance: RQ3 (difference in macro-F1 x 100)

```
Significant after Holm correction:
           test        set   model              comparison  diff  ci_low  \
12     uci_test  seen_r100   mBERT    augmented - standard  1.51    0.67   
13     uci_test  seen_r100   mBERT   normalized - standard  2.96    1.91   
16     uci_test  seen_r100   XLM-R   normalized - standard  1.80    0.76   
45  rusa_target  seen_r100  TF-IDF    augmented - standard  1.75    1.13   
46  rusa_target  seen_r100  TF-IDF   normalized - standard  2.54    1.85   
49  rusa_target  seen_r100   mBERT   normalized - standard  1.89    1.25   
50  rusa_target  seen_r100   mBERT  augmented - normalized -0.97   -1.50   
51  rusa_target  seen_r100   XLM-R    augmented - standard  0.92    0.44   
52  rusa_target  seen_r100   XLM-R   normalized - standard  1.91    1.34   
53  rusa_target  seen_r100   XLM-R  augmented - normalized -0.99   -1.52   

    ci_high    p  p_holm significant  
12     2.29  0.0     0.0         yes  
13     4.02  0.0     0.0         yes  
16     2.88  0.0     0.0         yes  
45     2.35  0.0     0.0         yes  
46     3.24  0.0     0.0         yes  
49     2.50  0.0     0.0         yes  
50    -0.44  0.0     0.0         yes  
51     1.39  0.0     0.0         yes  
52     2.50  0.0     0.0         yes  
53    -0.48  0.0     0.0         yes  
Full table (diff = macro-F1 x100):
comparison                      augmented - normalized  augmented - standard  \
test        set         model                                                  
rusa_target clean       TF-IDF                    0.10                  0.47   
                        XLM-R                    -0.34                 -0.39   
                        mBERT                    -0.02                 -0.14   
            seen_r100   TF-IDF                   -0.80                  1.75   
                        XLM-R                    -0.99                  0.92   
                        mBERT                    -0.97                  0.91   
            unseen_r100 TF-IDF                    0.25                  0.54   
                        XLM-R                     0.16                 -0.26   
                        mBERT                     0.25                 -0.03   
            unseen_r50  TF-IDF                   -0.02                  0.41   
                        XLM-R                    -0.39                 -0.55   
                        mBERT                    -0.18                 -0.31   
uci_test    clean       TF-IDF                    1.34                  0.77   
                        XLM-R                     0.50                  0.17   
                        mBERT                     0.38                  0.18   
            seen_r100   TF-IDF                   -0.37                  1.58   
                        XLM-R                    -0.85                  0.95   
                        mBERT                    -1.45                  1.51   
            unseen_r100 TF-IDF                    0.57                 -0.07   
                        XLM-R                     0.43                 -0.03   
                        mBERT                     0.44                  0.71   
            unseen_r50  TF-IDF                    0.52                  0.31   
                        XLM-R                     0.31                  0.03   
                        mBERT                     0.47                  0.62   

comparison                      normalized - standard  
test        set         model                          
rusa_target clean       TF-IDF                   0.38  
                        XLM-R                   -0.04  
                        mBERT                   -0.12  
            seen_r100   TF-IDF                   2.54  
                        XLM-R                    1.91  
                        mBERT                    1.89  
            unseen_r100 TF-IDF                   0.29  
                        XLM-R                   -0.41  
                        mBERT                   -0.28  
            unseen_r50  TF-IDF                   0.43  
                        XLM-R                   -0.16  
                        mBERT                   -0.13  
uci_test    clean       TF-IDF                  -0.57  
                        XLM-R                   -0.33  
                        mBERT                   -0.20  
            seen_r100   TF-IDF                   1.94  
                        XLM-R                    1.80  
                        mBERT                    2.96  
            unseen_r100 TF-IDF                  -0.63  
                        XLM-R                   -0.45  
                        mBERT                    0.27  
            unseen_r50  TF-IDF                  -0.21  
                        XLM-R                   -0.28  
                        mBERT                    0.15
```

## Prediction flips (% of respelled sentences whose prediction changes)

```
set                            seen_r100  unseen_r50 unseen_r100
uci_test    tfidf standard    16.2 ± 0.0  12.3 ± 0.0  15.9 ± 0.0
                  augmented   11.0 ± 0.0  13.2 ± 0.0  15.8 ± 0.0
                  normalized   1.5 ± 0.0  11.9 ± 0.0  15.2 ± 0.0
            mbert standard    18.2 ± 0.7  13.6 ± 0.5  17.7 ± 0.8
                  augmented   14.5 ± 1.8  13.1 ± 0.5  16.5 ± 1.2
                  normalized   4.6 ± 0.3  12.2 ± 2.0  15.4 ± 1.5
            xlmr  standard    17.1 ± 0.6  12.9 ± 0.6  16.9 ± 0.7
                  augmented   15.4 ± 0.3  12.6 ± 0.8  15.7 ± 0.8
                  normalized   3.4 ± 0.2  12.1 ± 0.4  15.9 ± 0.6
rusa_target tfidf standard    19.5 ± 0.0  13.0 ± 0.0  17.0 ± 0.0
                  augmented   12.5 ± 0.0  13.1 ± 0.0  18.2 ± 0.0
                  normalized   1.4 ± 0.0  12.9 ± 0.0  17.4 ± 0.0
            mbert standard    18.9 ± 0.8  13.7 ± 1.3  17.6 ± 1.2
                  augmented   14.8 ± 1.2  13.0 ± 1.4  16.4 ± 1.4
                  normalized   3.2 ± 0.1  11.9 ± 0.8  15.3 ± 1.1
            xlmr  standard    17.0 ± 0.6  12.2 ± 0.3  16.0 ± 0.4
                  augmented   14.4 ± 0.4  11.6 ± 0.4  15.5 ± 0.3
                  normalized   2.4 ± 0.3  10.8 ± 0.7  14.6 ± 0.8
```

## Share of errors by confusion type, standard models (%)

```
test                        uci_test  rusa_target
model confusion                                  
mbert negative -> neutral       18.1         16.9
      negative -> positive      11.9          9.9
      neutral -> negative       19.8         25.3
      neutral -> positive       20.9         15.1
      positive -> negative      14.1         17.3
      positive -> neutral       15.1         15.5
tfidf negative -> neutral       19.3         18.9
      negative -> positive       9.2          7.9
      neutral -> negative       21.0         24.8
      neutral -> positive       19.4         15.3
      positive -> negative      13.3         14.7
      positive -> neutral       17.8         18.4
xlmr  negative -> neutral       19.5         18.1
      negative -> positive      11.1          7.0
      neutral -> negative       19.5         27.8
      neutral -> positive       17.3         14.9
      positive -> negative      12.9         15.4
      positive -> neutral       19.6         16.7
```
