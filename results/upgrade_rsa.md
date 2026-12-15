# Upgrade comparison: rsa

Protocol: protein-level split (352 train / 70 test proteins), seeds [0, 1, 2], XGBoost baseline parameters, MCC-optimal threshold chosen on a 15% protein hold-out of the training set. Reference arm: `F_150M`.

| arm | features | accuracy | precision | recall | F1 | MCC | PR-AUC |
|---|---|---|---|---|---|---|---|
| **F_150M** | 1034 | 0.769 | 0.422 | 0.458 | 0.439 | 0.294 | 0.434 |
| F_150M_rsa | 1050 | 0.782 | 0.458 | 0.565 | 0.506 | 0.371 | 0.522 |
| H | 394 | 0.754 | 0.384 | 0.401 | 0.392 | 0.238 | 0.374 |
| H_rsa | 410 | 0.766 | 0.427 | 0.534 | 0.475 | 0.330 | 0.466 |

Seed-ensemble values above. Per-seed mean±std:

| arm | MCC | PR-AUC |
|---|---|---|
| F_150M | 0.281±0.006 | 0.420±0.002 |
| F_150M_rsa | 0.355±0.004 | 0.506±0.007 |
| H | 0.207±0.010 | 0.355±0.004 |
| H_rsa | 0.310±0.008 | 0.453±0.003 |

Paired protein-level bootstrap (1000 resamples of the 70 test proteins), each arm minus `F_150M`:

| arm | ΔMCC | 95% CI | P(better) | ΔPR-AUC | 95% CI | P(better) |
|---|---|---|---|---|---|---|
| F_150M_rsa | +0.077 | +0.049..+0.107 | 1.00 | +0.087 | +0.060..+0.116 | 1.00 |
| H | -0.057 | -0.093..-0.020 | 0.00 | -0.060 | -0.094..-0.028 | 0.00 |
| H_rsa | +0.036 | -0.007..+0.081 | 0.95 | +0.031 | -0.014..+0.075 | 0.91 |

A 95% CI that contains 0 means the change is not distinguishable from noise on this test set.
