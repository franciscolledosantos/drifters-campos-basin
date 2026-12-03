**Table S_x.** Hyperparameter sensitivity, ERA5 forcing, GroupKFold by drifter

(a) LightGBM, 10 folds

| LightGBM variant                                                            |   Error 24 h (km) |   Error 48 h (km) |   Error 72 h (km) |   Skill score 72 h |
|:----------------------------------------------------------------------------|------------------:|------------------:|------------------:|-------------------:|
| LightGBM + history: n_estimators = 300                                     |              9.58 |             19.96 |             30.33 |               0.55 |
| LightGBM + history: num_leaves = 15                                        |              9.65 |             19.95 |             30.35 |               0.55 |
| LightGBM + history: baseline (63 leaves, lr 0.05, 600 trees, min_child 50) |              9.91 |             20.48 |             30.98 |               0.54 |
| LightGBM + history: learning_rate = 0.02 (1500 trees)                      |              9.9  |             20.5  |             31.04 |               0.54 |
| LightGBM + history: min_child_samples = 10                                 |              9.92 |             20.52 |             31.07 |               0.54 |
| LightGBM + history: learning_rate = 0.1 (300 trees)                        |             10.03 |             20.59 |             31.15 |               0.54 |
| LightGBM + history: min_child_samples = 200                                |             10.02 |             20.67 |             31.24 |               0.54 |
| LightGBM + history: no subsampling                                         |              9.93 |             20.65 |             31.32 |               0.54 |
| LightGBM + history: num_leaves = 255                                       |             10.1  |             20.79 |             31.42 |               0.53 |
| LightGBM + history: n_estimators = 1200                                    |             10.31 |             21.03 |             31.65 |               0.53 |

(b) Transformer, folds 1–5 of 10 (reduced grid)

| Transformer variant                                              |   Error 24 h (km) |   Error 48 h (km) |   Error 72 h (km) |   Skill score 72 h |
|:-----------------------------------------------------------------|------------------:|------------------:|------------------:|-------------------:|
| Transformer: model dimension = 16                               |              8.11 |             17.22 |             27.05 |               0.6  |
| Transformer: learning rate = 0.001                              |              8.13 |             17.39 |             27.07 |               0.59 |
| Transformer: encoder layers = 1                                 |              8.35 |             17.69 |             27.56 |               0.59 |
| Transformer: baseline (d=32, 2 layers, 8 epochs, lr 2e-3, 24 h) |              8.22 |             17.73 |             27.74 |               0.59 |
| Transformer: encoder layers = 4                                 |              8.61 |             18.63 |             29.06 |               0.57 |
| Transformer: history length = 6 h                               |              9.17 |             19.03 |             29.23 |               0.55 |
| Transformer: model dimension = 64                               |              8.77 |             18.86 |             29.69 |               0.56 |
