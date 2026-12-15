# Upgrade comparison: esm650

Protocol: protein-level split (352 train / 70 test proteins), seeds [0, 1, 2], XGBoost baseline parameters, MCC-optimal threshold chosen on a 15% protein hold-out of the training set. Reference arm: `F_150M_rsa`.

| arm | features | accuracy | precision | recall | F1 | MCC | PR-AUC |
|---|---|---|---|---|---|---|---|
| **F_150M_rsa** | 1050 | 0.782 | 0.458 | 0.565 | 0.506 | 0.371 | 0.522 |
| F_650M_rsa | 1690 | 0.792 | 0.478 | 0.548 | 0.511 | 0.381 | 0.528 |
| F_650M | 1674 | 0.774 | 0.436 | 0.479 | 0.457 | 0.315 | 0.458 |

Seed-ensemble values above. Per-seed mean±std:

| arm | MCC | PR-AUC |
|---|---|---|
| F_150M_rsa | 0.355±0.004 | 0.506±0.007 |
| F_650M_rsa | 0.372±0.003 | 0.517±0.004 |
| F_650M | 0.295±0.006 | 0.440±0.005 |

Paired protein-level bootstrap (1000 resamples of the 70 test proteins), each arm minus `F_150M_rsa`:

| arm | ΔMCC | 95% CI | P(better) | ΔPR-AUC | 95% CI | P(better) |
|---|---|---|---|---|---|---|
| F_650M_rsa | +0.011 | -0.011..+0.031 | 0.83 | +0.006 | -0.014..+0.028 | 0.72 |
| F_650M | -0.056 | -0.089..-0.022 | 0.00 | -0.064 | -0.094..-0.035 | 0.00 |

A 95% CI that contains 0 means the change is not distinguishable from noise on this test set.
