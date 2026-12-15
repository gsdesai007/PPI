# Explainable, class-balanced PPI-site prediction

Residue-level protein–protein interaction (PPI) site prediction with protein-language-model
embeddings (ESM-2) + PSSM/DSSP, CTGAN balancing, XGBoost, and SHAP.

Data: DeepPPISP benchmark (Dset_72, Dset_186, PDBset_164 = 422 proteins) in `data_cache/` (read-only copy).

## Status
- [x] **Phase 1 – data foundation**
- [x] **Phase 2 – baselines, global features, CV, leakage test, DNN** (results below)
- [x] **Phase 3 – ESM-2 features** (35M, then 150M which is now used; wider-context features tested, no gain; results below)
- [x] **Phase 4 – CTGAN balancing** (results below)
- [x] **Phase 5 – tuning and final evaluation** (results below) · [x] **Phase 6 – SHAP** (results below) · [x] **Phase 7 – demo app**
- [x] **Phase 8 – RSA, ESM-2 650M, finished tuning** (results below). **RSA is the single biggest gain in the project: fused MCC 0.294 -> 0.371.**
  650M embeddings and the completed 16-trial search both gave nothing measurable. Final report and slides still to write.

> Numbers in the sections below were regenerated with xgboost 3.4.1; earlier sections were produced with an older 2.x,
> which shifts individual seeds a little (the reference fused arm reproduced at MCC 0.294 against the 0.290 recorded earlier).

## Reproduce: data preparation
```bash
pip install -r requirements.txt
python src/audit_dssp_alignment.py   # writes configs/dssp_shifts.csv + results/dssp_alignment*.{json,csv}
python src/data_loading.py           # writes data/processed/residues.parquet, proteins.csv, results/data_audit.json
python src/compute_rsa.py --download # downloads 223 PDB entries, writes data/processed/rsa.parquet (~4 min)
python src/eda.py                    # writes results/figures/*.png
python -m pytest tests -q            # data, feature, metric and balancing invariants
```

## Baseline results (handcrafted features)
Features: 7-residue window of one-hot + PSSM + DSSP = 343 (no RSA, no global block). XGBoost with the paper's
settings (depth 9, lr 0.01, min_child_weight 5, 600 trees). Fixed 70-protein test split, 5 seeds
(different validation proteins), mean±std. "val-tuned" = MCC-optimal threshold chosen on held-out TRAIN proteins.

| arm | threshold | accuracy | precision | recall | f1 | mcc | pr_auc |
|---|---|---|---|---|---|---|---|
| all-negative | - | 0.802 | 0.000 | 0.000 | 0.000 | 0.000 | 0.198 |
| unbalanced | 0.5 | 0.802±0.000 | 0.807±0.127 | 0.002±0.001 | 0.004±0.002 | 0.030±0.009 | 0.284±0.004 |
| unbalanced | val-tuned | 0.657±0.064 | 0.278±0.022 | 0.432±0.153 | 0.320±0.054 | 0.128±0.014 | 0.284±0.004 |
| weighted | 0.5 | 0.705±0.005 | 0.292±0.004 | 0.342±0.008 | 0.315±0.003 | 0.130±0.004 | 0.287±0.001 |
| weighted | val-tuned | 0.682±0.050 | 0.285±0.018 | 0.385±0.103 | 0.319±0.024 | 0.128±0.004 | 0.287±0.001 |

Reproduce: `python -X utf8 src/baseline_xgboost.py --seeds 0 1 2 3 4` (about 2 min). Raw numbers: `results/baseline_results.json`.

### Baseline diagnostics (tree count, cross-validation, leakage test, DNN)
`python -X utf8 src/baseline_diagnostics.py all` (about 40 min on CPU; raw numbers in `results/baseline_{sweep,cv,leakage_test,dnn}.json`).
All rows use an MCC-optimal threshold chosen on held-out validation data. Mean±std.

| Setting | Features | Model | MCC | PR-AUC | Recall |
|---|---|---|---|---|---|
| **Protein-level 5-fold CV (422 proteins)** | local | XGB unbalanced | 0.113±0.014 | 0.229±0.018 | 0.325 |
| | local | XGB weighted | 0.104±0.026 | 0.225±0.020 | 0.258 |
| | local+global | XGB unbalanced | **0.204±0.013** | 0.303±0.013 | 0.451 |
| | local+global | XGB weighted | 0.193±0.012 | 0.289±0.011 | 0.443 |
| **Random residue-level 80/20 (paper-style)** | local | XGB unbalanced | 0.134±0.007 | 0.246 | 0.371 |
| | local+global | XGB unbalanced | **0.345±0.005** | 0.440 | 0.564 |
| | local+global | XGB weighted | 0.331±0.007 | 0.430 | 0.476 |
| **Fixed test split (70 proteins)** | local | DNN (1024-256) | 0.106±0.024 | 0.268±0.009 | 0.341 |
| | local+global | DNN | 0.186±0.012 | 0.329±0.013 | 0.468 |

Findings
1. **Not undertrained.** Early stopping (lr 0.01, up to 3000 trees) leaves PR-AUC at about 0.29 (local); best tree count
   ranges 205-2960 across seeds, i.e. a flat optimum. More trees do not fix the low MCC.
2. **Global context helps under a fair protein-level split:** MCC 0.11 -> 0.20 (CV, low fold-to-fold std).
3. **Leakage inflates the global-feature gain.** With a random residue split the same model scores MCC 0.345 vs 0.204
   protein-level (about +0.14). Global features are constant within a protein, so the model can recognise the protein.
   With local features the gap is small (0.134 vs 0.113). This is consistent with, but does not prove, the paper's
   0.305 being partly inflated: our global block is a compact stand-in (51 summary values), not the paper's 500-residue block.
4. **Learner trade-off matches the paper:** the DNN has higher recall at 0.5 (0.50-0.54) but not higher MCC than XGBoost.
5. Simple imbalance fixes (threshold tuning, class weights) give about the same MCC as each other; CTGAN must beat these.

Caveats: no RSA in the data; protein-level test split has 19.8% positives vs 14.7% train; CV thresholds come from a 15%
inner hold-out of training proteins.

## ESM-2 feature results (35M embeddings)
Embeddings: `python src/embed_esm.py --model 35M` (53 s on CPU; 88,040 x 480, float16, `data/processed/esm2_35M.npy`; proteins > 1000 residues
use overlapping chunks, overlaps averaged). Comparison: `python -X utf8 src/feature_set_comparison.py 35M` (about 1 h on CPU).
Protocol for every row: protein-level 5-fold CV over all 422 proteins, XGBoost (depth 9, lr 0.03, colsample 0.5, early stopping on a 15%
protein hold-out), MCC-optimal threshold chosen on that hold-out. No balancing yet. Mean±std over folds.

| Features | # | Accuracy | Precision | Recall | MCC | PR-AUC |
|---|---|---|---|---|---|---|
| H handcrafted (window + global) | 394 | 0.775 | 0.319 | 0.367 | 0.205±0.018 | 0.314±0.018 |
| E ESM-2 only | 480 | 0.758 | 0.300 | 0.411 | 0.206±0.027 | 0.311±0.024 |
| E+G ESM-2 + global | 531 | 0.780 | 0.337 | 0.413 | 0.240±0.018 | 0.340±0.019 |
| **F fused (ESM-2 + window + global)** | 874 | **0.789** | **0.350** | 0.406 | **0.250±0.023** | **0.354±0.023** |

Paired per-fold gain over H: E +0.000 MCC (3/5 folds better); E+G +0.035 (5/5); F +0.045 MCC and +0.039 PR-AUC (5/5 folds).
XGBoost gain share in F: ESM-2 74%, global 19%, window PSSM 7%, DSSP 0.5%, one-hot 0.2% (a rough preview; the SHAP analysis comes later).

Findings
1. ESM-2 alone only **matches** the handcrafted baseline (MCC 0.206 vs 0.205); it does not beat it. 
2. Fusing ESM-2 with handcrafted + global features gives a **modest but consistent** gain (+0.045 MCC, better in all 5 folds, but fold 4 gain is only +0.002).
3. Accuracy stays at 0.76-0.79, below the all-negative baseline (~0.85 pooled); judge models by MCC / PR-AUC.
4. Fused MCC 0.25 is still below the paper's reported 0.305 (random split), consistent with the leakage test above.
Caveats: this comparison used the 35M model (150M was tested later and is now used, see below; 650M was tested and rejected); no RSA in this comparison; no class balancing.

### ESM-2 size and wider context
- **35M vs 150M** (`src/esm_size_comparison.py`, final-evaluation protocol, 3 seeds, 70 test proteins; `results/esm_size_comparison.json`):
  fused MCC 0.250 -> 0.274, PR-AUC 0.395 -> 0.423, accuracy 0.726 -> 0.759; sequence-only MCC 0.244 -> 0.269. Paired protein bootstrap: the PR-AUC gain
  for the fused model excludes zero (CI +0.003 to +0.054), the MCC gain does not (CI -0.008 to +0.048). Embedding with 150M takes about 3.5 min on CPU.
  650M has now been run: it gives +0.011 MCC over 150M on top of RSA, with a confidence interval that straddles zero, for 60% more features
  and about 4x the embedding cost (see "ESM-2 650M and the completed hyper-parameter search"). 150M stays.
- **Wider context and patch smoothing** (`src/context_experiment.py`, summary `results/context_experiment_summary.md`): adding the mean 150M embedding of the
  residues within ±7 lowered MCC in both seeds tested (0.256 vs 0.279, 0.267 vs 0.271); smoothing predicted probabilities over neighbours changed MCC by
  +0.007 (within noise) and lowered accuracy. Neither is used. Stopped after 5 of 9 models; the ±3/±15 variant was not run.

## Class-balancing results (including CTGAN)
`python -X utf8 src/balancing_comparison.py --epochs 200 --tag 35M` (about 1 h on CPU; CTGAN fit ~9 min/fold), then `python -X utf8 src/balancing_summary.py 35M`.
Raw: `results/balancing_comparison_35M.json`, tables: `results/balancing_summary_35M.md`.
Protocol: protein-level 5-fold CV; inside each fold PCA, CTGAN and SMOTE-NC see only that fold's training proteins; a 15% protein hold-out gives
early stopping + the MCC-optimal threshold; test folds stay at the natural class ratio. All arms use the SAME 82 inputs: amino acid + DSSP state
(categorical), 20 PSSM values, 32 PCA components of ESM-2 (47% variance). Window and global features are excluded (synthetic residues have neither).
CTGAN: 200 epochs, default hyper-parameters, 2 discrete columns.

| arm | accuracy | precision | recall | MCC | PR-AUC |
|---|---|---|---|---|---|
| none | 0.663 | 0.237 | 0.494 | 0.150±0.016 | 0.252±0.017 |
| class weight | 0.678 | 0.236 | 0.465 | 0.147±0.019 | 0.244±0.016 |
| random oversampling (1.0) | 0.626 | 0.223 | 0.559 | 0.148±0.015 | 0.243±0.018 |
| SMOTE-NC (0.5) | 0.640 | 0.224 | 0.516 | 0.138±0.014 | 0.231±0.017 |
| SMOTE-NC (1.0) | 0.574 | 0.205 | 0.603 | 0.128±0.012 | 0.224±0.012 |
| CTGAN (0.5) | 0.626 | 0.223 | 0.564 | 0.152±0.012 | 0.246±0.018 |
| CTGAN (1.0) | 0.626 | 0.222 | 0.560 | 0.149±0.016 | 0.245±0.013 |

Paired per-fold differences: CTGAN(0.5) − none = +0.002 MCC (better in 3/5 folds), −0.005 PR-AUC (1/5); CTGAN(1.0) − none = −0.001 MCC (2/5), −0.007 PR-AUC (0/5);
CTGAN − SMOTE-NC = +0.014 to +0.021 MCC and +0.015 to +0.021 PR-AUC (**5/5 folds**).
Synthetic-data fidelity (mean of 5 folds): CTGAN KS 0.141, corr-diff 0.080, real-vs-synthetic detector AUC 1.00, nearest-neighbour ratio 1.77;
SMOTE-NC KS 0.053, corr-diff 0.021, detector AUC 0.976, ratio 0.65 (closer to, partly copying, real rows).

Findings
1. **CTGAN gives no measurable benefit over not balancing** once the threshold is tuned on validation data (MCC 0.152 vs 0.150; PR-AUC slightly lower).
   The 2-fold interim lead (+0.010) disappeared with all 5 folds.
2. **CTGAN is consistently better than SMOTE-NC** (5/5 folds), but SMOTE-NC is the arm that *hurts* (below no-balancing), so this is not a strong claim for CTGAN.
3. Balancing mainly moves the precision/recall trade-off (recall 0.49 -> 0.56-0.60, precision 0.24 -> 0.21-0.22); it does not improve ranking (PR-AUC).
4. Un-tuned, balanced models are miscalibrated at threshold 0.5 (MCC at 0.5: CTGAN 0.06, SMOTE-NC 0.04-0.08, none 0.05; class weight / oversampling 0.15), so always tune the threshold on real validation data.
5. CTGAN rows are trivially separable from real minority rows (detector AUC 1.00) and match marginals worse than SMOTE-NC.
Caveats: reduced feature set (MCC 0.15 here vs 0.25 for the fused model in the ESM-2 feature comparison); CTGAN not tuned (200 epochs, defaults); CTGAN on the fused/global
features, longer training, and conditional generation were NOT tested; only the 35M ESM-2 model.

### Balancing extension (PRELIMINARY, 1 fold only): CTGAN on compact fused features
`python -X utf8 src/balancing_comparison.py --fused --epochs 200 --tag fused_35M` adds global-block PCs (8), chain length, relative position and
neighbour-PSSM PCs (8) to the 82 per-residue inputs (**100 inputs**). The run was **stopped deliberately after fold 0** (CTGAN fit took 49 min on
this CPU; folds 1-4 not run). Raw: `results/balancing_comparison_fused_35M.json`, table: `results/balancing_summary_fused_35M.md`.
Fold 0 only, MCC at validation-tuned threshold: none 0.222, class weight 0.219, random oversampling 0.212, SMOTE-NC 0.214 / 0.174,
**CTGAN 0.164 (ratio 0.5) / 0.191 (ratio 1.0)**; PR-AUC none 0.300 vs CTGAN 0.253 / 0.260. Real-vs-synthetic detector AUC for CTGAN rows 1.00.
Read-out: no sign that CTGAN helps; on this fold it is 0.03-0.06 MCC below no balancing. One fold has no error bars (earlier fold-to-fold spread
was about 0.015-0.02 MCC), so this supports, but does not prove, the 5-fold conclusion above. Also note compact fused features score higher
(fold 0 MCC 0.222) than the reduced 82-input set on the same fold (0.123), confirming that global/neighbour context matters.

## Relative solvent accessibility (RSA) — the largest single gain
The reference paper's Table 2 shows RSA lifting their MCC from 0.152 to 0.238, and this project did not have it.
**It is genuinely not in the DeepPPISP data:** the DSSP pickles are a pure one-hot of secondary structure
(`dssp_row_sum_counts_raw` in `results/data_audit.json`: 87,471 rows sum to 1, 649 rows to 0 — no accessibility value).

`src/compute_rsa.py --download` therefore computes it from structure:
1. Download the mmCIF entry for each of the 223 PDB entries behind the 422 chains (`files.rcsb.org`, ~38 MB, 9 s).
2. Keep only the chains named in the protein id (`1e4k_AB` -> chains A and B; `2WD5A` -> chain A) and only standard
   amino-acid residues (MSE read as MET).
3. Per-residue SASA with Shrake-Rupley **over those chains alone, with the binding partner removed**. This is the
   step that matters: computing SASA on the whole crystal complex would bury exactly the interface residues that are
   the prediction target, i.e. it would leak the labels into the feature.
4. RSA = SASA / maxASA, Tien et al. (2013) theoretical maxima.
5. Global alignment of the structure's residue sequence to the DeepPPISP sequence; unresolved residues get rsa = 0 and
   `rsa_missing = 1`, the same convention the project already uses for missing DSSP rows.

Audit (`results/rsa_audit.json`, `results/rsa_per_protein.csv`): **100% of 88,040 residues mapped, all 422 proteins at
full coverage, mean sequence identity 0.9992 over the alignment**, median RSA 0.227. Sanity check against the labels:
interface residues average RSA 0.377 versus 0.243 for non-interface, and only 3.8% of interface residues are buried
(RSA < 0.05) versus 28.7% of non-interface residues — the expected direction for unbound-form accessibility.

RSA enters the window block (2 values x 7 offsets) and the global block (chain mean of each), so the fused set grows
from 1034 to 1050 features and the handcrafted set from 394 to 410. `USE_RSA` in `src/model_utils.py` is the switch.
Set S (sequence-only, the demo model) never gets RSA, because a bare FASTA sequence has no structure.

`python -X utf8 src/upgrade_comparison.py --tag rsa --arm F_150M=F --arm F_150M_rsa=F,rsa --arm H=H --arm H_rsa=H,rsa`
(about 40 min on 4 CPU threads). Identical protocol to the final evaluation — same 352/70 protein split, same XGBoost
settings, 3 seeds, seed-probability ensemble. Raw: `results/upgrade_rsa.{json,md}`.

| arm | # features | accuracy | precision | recall | F1 | MCC | PR-AUC |
|---|---|---|---|---|---|---|---|
| fused, ESM-2 150M (previous final model) | 1034 | 0.769 | 0.422 | 0.458 | 0.439 | 0.294 | 0.434 |
| **fused + RSA** | 1050 | 0.782 | 0.458 | 0.565 | **0.506** | **0.371** | **0.522** |
| handcrafted (window + global) | 394 | 0.754 | 0.384 | 0.401 | 0.392 | 0.238 | 0.374 |
| handcrafted + RSA | 410 | 0.766 | 0.427 | 0.534 | 0.475 | 0.330 | 0.466 |

Paired protein-level bootstrap (1000 resamples of the 70 test proteins), each arm minus the fused reference:

| arm | ΔMCC | 95% CI | P(better) | ΔPR-AUC | 95% CI | P(better) |
|---|---|---|---|---|---|---|
| fused + RSA | **+0.077** | +0.049..+0.107 | 1.00 | **+0.087** | +0.060..+0.116 | 1.00 |
| handcrafted | -0.057 | -0.093..-0.020 | 0.00 | -0.060 | -0.094..-0.028 | 0.00 |
| handcrafted + RSA | +0.036 | -0.007..+0.081 | 0.95 | +0.031 | -0.014..+0.075 | 0.91 |

Findings
1. **RSA is the biggest improvement this project has found.** +0.077 MCC and +0.087 PR-AUC on the fused model, better
   in 1000 of 1000 bootstrap resamples, from 16 added features. For comparison, moving from handcrafted features to
   ESM-2 fusion was worth +0.067 MCC, and 35M -> 150M embeddings +0.024.
2. On handcrafted features alone the gain is **+0.092 MCC (0.238 -> 0.330)**, which reproduces the pattern of the
   paper's Table 2 (0.152 -> 0.238) on a stricter split.
3. SHAP puts RSA at **14.5% of total feature importance from 16 of 1050 features**, second only to the whole 640-dim
   ESM-2 block, and far above the window PSSM block (8.9% from 140 features).
4. Recall improves most (0.458 -> 0.565 at a comparable precision), which is where this model was weakest.

Caveats, and they matter for the write-up
- **Bound-form coordinates.** SASA is computed with the partner chains removed, so the interface is not buried, but
  the coordinates still come from the co-crystal and side chains sit in their bound conformation. DeepPPISP and the
  reference paper do the same, so the comparison here is fair, but this is **not** blind prediction from an unbound or
  predicted (e.g. AlphaFold) structure, and the real-world number would be lower. Re-running `compute_rsa.py` against
  predicted structures is the obvious next experiment.
- **The demo app cannot use RSA**, because it scores a pasted sequence. The research model and the deployable
  sequence-only model have diverged further apart as a result (MCC 0.371 vs 0.273).
- RSA is derived from the same structures the labels were derived from. The labels are defined by inter-chain contact
  distance, not by accessibility, so this is not circular, but both come from one crystal structure.

## ESM-2 650M and the completed hyper-parameter search
Both were tried and **neither is worth keeping.**

**ESM-2 650M** (`python src/embed_esm.py --model 650M`, 14 min on 4 CPU threads, 88,040 x 1280 float16 = 225 MB;
comparison `python -X utf8 src/upgrade_comparison.py --tag esm650 --arm F_150M_rsa=F,rsa --arm F_650M_rsa=F,rsa,esm=650M --arm F_650M=F,esm=650M`).
Raw: `results/upgrade_esm650.{json,md}`.

| arm | # features | accuracy | F1 | MCC | PR-AUC | ΔMCC vs 150M+RSA (95% CI) |
|---|---|---|---|---|---|---|
| fused 150M + RSA | 1050 | 0.782 | 0.506 | 0.371 | 0.522 | — |
| fused 650M + RSA | 1690 | 0.792 | 0.511 | 0.381 | 0.528 | +0.011 (-0.011..+0.031) |
| fused 650M, no RSA | 1674 | 0.774 | 0.457 | 0.315 | 0.458 | -0.056 (-0.089..-0.022) |

650M buys **+0.011 MCC and +0.006 PR-AUC, with a CI that straddles zero** (better in 83% of resamples, so suggestive but
not established), for 60% more features and roughly 4x the embedding cost. Keep 150M. Note also that 650M **without**
RSA (MCC 0.315) is far behind 150M **with** RSA (0.371): the feature mattered much more than the model size.

**Hyper-parameter search, finished** (`python -X utf8 src/tune_hyperparameters.py --trials 16 --lr 0.1 --set F --rsa`,
about 70 min; the earlier run stopped at 3 trials when the laptop overheated). 16 trials, 4 complete and 12 pruned after
the first inner fold. Best inner-CV PR-AUC 0.4567 against 0.4520 for the project's existing settings — **a gain of
+0.005, which did not transfer**: trained with the tuned parameters the held-out result was slightly *worse*
(ΔMCC -0.009, CI -0.020..+0.001; ΔPR-AUC -0.009, CI -0.016..-0.002, excluding zero). That run is kept in
`results/final_evaluation_tuned_params.{json,log}` and `results/best_params_F_rsa.json`.
`MIN_TUNING_GAIN` in `src/final_evaluation.py` now requires at least +0.01 inner-CV PR-AUC before tuned parameters are
adopted, so the final model keeps depth 9 / min_child_weight 5 / colsample 0.5. Honest caveat: that 0.01 figure was
chosen after seeing the comparison above, so treat it as a rule for future searches rather than an independent check
of this one. Twelve of sixteen trials were pruned after one fold, so this remains a small search — it is evidence that
the defaults are hard to beat cheaply, not that they are optimal.

## Final evaluation on held-out test proteins
`PPI_N_JOBS=6 python -X utf8 src/final_evaluation.py --seeds 0 1 2` (about 15 min at 6 threads). Raw: `results/final_evaluation.json`,
per-residue test probabilities: `results/test_predictions.parquet`, saved models: `models/final_model_F.json`, `models/demo_model_S.json`
(+ `_meta.json` with feature names and the validation-chosen threshold).
Train on the 352 DeepPPISP training proteins, test on the 70 held-out proteins (19.8% positive residues). Each of 3 seeds changes the 15%
validation proteins used for early stopping and for the MCC-optimal threshold; test proteins never influence training, stopping, thresholds or tuning.
Hyper-parameter search: finished at 16 trials on the RSA feature set and **found nothing better than the starting settings**
(depth 9, min_child_weight 5, colsample 0.5) — see "ESM-2 650M and the completed hyper-parameter search" above. The final models use
those settings, trained at lr 0.05 with early stopping.

**Current models use ESM-2 150M + RSA** (`ESM_SIZE` and `USE_RSA` in `src/model_utils.py`). Per-seed results and the 3-seed ensemble
(probabilities of the three seed models averaged, threshold = mean of the three validation thresholds):

| model | # features | accuracy | precision | recall | F1 | MCC (mean±std over seeds) | PR-AUC | ensemble accuracy / MCC / PR-AUC | MCC 95% CI | PR-AUC 95% CI |
|---|---|---|---|---|---|---|---|---|---|---|
| Handcrafted + RSA | 410 | 0.752 | 0.412 | 0.529 | 0.457 | 0.310±0.008 | 0.453±0.003 | 0.766 / 0.330 / 0.466 | 0.29–0.37 | 0.41–0.52 |
| **Fused model (final), ESM-2 150M + RSA** | 1050 | **0.772** | 0.451 | 0.554 | **0.490** | **0.355±0.004** | **0.506±0.007** | **0.782 / 0.371 / 0.522** | 0.32–0.42 | 0.47–0.58 |
| Sequence-only (demo), ESM-2 150M, no RSA | 662 | 0.757 | 0.410 | 0.416 | 0.397 | 0.258±0.008 | 0.404±0.004 | 0.773 / 0.273 / 0.418 | 0.22–0.33 | 0.37–0.48 |
| *previous fused model, ESM-2 150M, no RSA* | 1034 | 0.759 | 0.409 | 0.446 | 0.439 | 0.274±0.006 | 0.423±0.005 | 0.767 / 0.290 / 0.440 | 0.24–0.34 | 0.38–0.50 |
| *fused model, ESM-2 35M, no RSA* | 874 | 0.726 | 0.369 | 0.487 | – | 0.250±0.006 | 0.395±0.002 | – / 0.27 / 0.41 | 0.22–0.32 | 0.36–0.47 |

95% CIs come from resampling whole test proteins (1000 bootstrap draws) on the 3-seed ensemble. Paired differences (same resampled proteins):
- Fused − handcrafted (both with RSA): ΔMCC +0.041 (95% CI +0.009 to +0.071), ΔPR-AUC +0.056 (CI +0.031 to +0.082); the interval excludes zero.
  This gap is **narrower** than it was before RSA (+0.067 MCC): accessibility helps the cheap handcrafted model proportionally more, so the
  language model's advantage shrinks once RSA is available.
- Fused − sequence-only: ΔMCC +0.098 (CI +0.065 to +0.136), ΔPR-AUC +0.103 (CI +0.072 to +0.136). The sequence-only model used to be
  statistically indistinguishable from the fused model; it no longer is, purely because it cannot use RSA.
- The saved model files are the seed-0 models (fused: MCC 0.351 at threshold 0.08; demo: MCC 0.258, PR-AUC 0.403), not the 3-seed ensemble.
The 35M-era models and results are kept in `models/archive_35M/` and `results/archive_35M/`.

Caveats: one fixed 70-protein split (wide absolute intervals: MCC about 0.32–0.42); PR-AUC depends on prevalence, so these test-split numbers are not comparable with cross-validation numbers above (test split has more positives);
the MCC-optimal threshold is unstable across seeds (0.08–0.22 for the fused model), so report threshold-free PR-AUC alongside MCC;
RSA comes from bound-form crystal coordinates with the partner removed (see the RSA section's caveats);
published numbers use different splits and are not directly comparable (next section).

### Comparison with the reference study (Kulkarni et al., 2025)
| | split | accuracy | MCC |
|---|---|---|---|
| Reference: XGBoost, CTGAN-balanced, local + global (their best, as reported) | random residue-level 80/20 | 0.831 | 0.305 |
| Reference: deep network, CTGAN-balanced, local + global (as reported) | random residue-level 80/20 | 0.641 | 0.298 |
| Ours: XGBoost, local + global handcrafted, no balancing (leakage test above) | random residue-level 80/20 (paper-style) | 0.794 | **0.345** |
| Ours: same handcrafted baseline (no RSA) | protein-level (70 unseen proteins) | 0.685 | 0.208 |
| Ours: fused model, ESM-2 150M, no RSA | protein-level (70 unseen proteins) | 0.767 | 0.290 |
| Ours: handcrafted + RSA | protein-level (70 unseen proteins) | 0.766 | 0.330 |
| **Ours: final fused model, ESM-2 150M + RSA, 3-seed ensemble** | **protein-level (70 unseen proteins)** | **0.782** | **0.371** |

Under the reference study's own random residue split, our handcrafted XGBoost already exceeds their best reported MCC without CTGAN; the same model drops to
MCC 0.21 when whole proteins are held out, so random residue splits inflate scores. CTGAN gave no measurable gain under protein-level evaluation (class-balancing
section). Accuracy is not a useful headline here: predicting "non-interface" for every residue scores about 0.80–0.85.

**With RSA the final model's MCC (0.371) now exceeds the paper's best reported MCC (0.305) while being evaluated on the stricter split** — the paper's
number comes from a random residue split, which this project's own leakage test shows inflates MCC by roughly +0.14 on the same model. Accuracy is still
below their 0.831, but their accuracy is close to the all-negative baseline, so it carries little information; MCC and PR-AUC are the comparable figures.
A like-for-like claim would need their exact RSA definition and their split, neither of which is published in full.

## SHAP explainability and within-protein ranking
`python -X utf8 src/explain_shap.py` (about 1 min) and `python -X utf8 src/per_protein_ranking.py`. Outputs: `results/shap_family_importance.json`,
`results/per_protein_ranking.json`, figures `results/figures/shap_*.png`. SHAP (exact TreeExplainer) explains the final fused model on 3,000 random
held-out test residues; additivity check max error 2.4e-05 (explanations add up to the model's scores). Numbers below are for the final
ESM-2 150M + RSA fused model (the 35M-era values are in `results/archive_35M/`).
SHAP describes what the MODEL relies on, not why proteins bind: it does not show biological causation.

Share of total mean |SHAP| by feature family:

| family | # features | share | share before RSA |
|---|---|---|---|
| ESM-2 embedding (150M) | 640 | 66.5% | 79.6% |
| **window: RSA (solvent accessibility)** | **14** | **13.3%** | – |
| window: PSSM | 140 | 8.9% | 6.0% |
| global: amino-acid composition | 20 | 3.2% | 4.6% |
| global: length / relative position | 2 | 2.4% | 4.2% |
| global: mean PSSM | 20 | 1.8% | 2.5% |
| global: DSSP fractions | 9 | 1.2% | 2.6% |
| window: DSSP | 63 | 1.2% | 0.5% |
| global: mean RSA | 2 | 1.2% | – |
| window: residue identity (one-hot) | 140 | 0.2% | 0.1% |

Findings
0. **RSA is 14.5% of all importance from 16 of 1050 features.** The residue's own accessibility, `rsa@+0`, has mean |SHAP| 1.28 — about
   **5x the next interpretable feature** (`g_log_len`, 0.265) and more than the entire 140-feature window-PSSM block. It takes the top spot
   that protein length used to hold. Accessibility at the two immediate neighbours also ranks in the top six.
1. **ESM-2 still carries most of the signal but less of it** (66.5%, down from 79.6% before RSA), spread over many dimensions (the 10 most important dimensions hold only a small share of ESM importance), so individual ESM dimensions are not interpretable.
2. **Evolutionary profile (PSSM) is the main interpretable family** (6%); PSSM column 12 (lysine, BLAST order) at the residue's neighbours is the strongest window feature, and higher values lower the predicted interface probability. DSSP and residue-identity one-hots contribute almost nothing (0.5% and 0.1%).
3. **Local context is now much more centred on the residue itself** (share of window |SHAP| by offset: -3: 7%, -2: 5%, -1: 9%, 0: 56%, 1: 11%, 2: 5%, 3: 7%; it was 23% at offset 0 before RSA). The residue's own accessibility dominates its neighbourhood.
4. **Protein length drops to second** among interpretable features (mean |SHAP| 0.265, now about 1/5 of `rsa@+0`): short proteins get a push up, long proteins a push down. Across the 70 test proteins, length and interface fraction have Spearman -0.71, so this is a real size prior, but it ranks PROTEINS, not residues.
5. **How much is the size prior?** Scoring every residue with only its protein's mean predicted probability gives pooled PR-AUC 0.325 (chance = 0.198); the full model gives 0.522. So roughly 39% of the pooled gain over chance is reproducible from the per-protein average alone — down from 44% before RSA, i.e. more of the model's skill is now genuinely per-residue. Pooled metrics still overstate within-protein skill.
6. **Within-protein ranking improved substantially:** treating each of the 70 test proteins as its own ranking problem, the fused model's mean average precision is **0.550 (was 0.472)**, above its own base rate in **70/70** proteins (was 66/70), and above the handcrafted-plus-RSA baseline (0.497) in 48/70 proteins (mean gain +0.053).
7. Example per-residue figures (best / median / weakest test protein): `results/figures/shap_protein_3e1z_B.png`, `shap_protein_3ZEUD.png`, `shap_protein_2d5r_A.png`. Performance varies a lot between proteins.
Caveats: SHAP computed on a 3,000-residue sample of one split; relative chain position also shifts scores (earlier residues score higher), which may reflect dataset-specific artefacts rather than biology (not tested).

## Demo app: Samyoga (Streamlit)
```bash
python src/demo_assets.py                 # once: precompute held-out probabilities, threshold curve, family importance
python -m streamlit run app/streamlit_app.py
```
Opens at http://localhost:8501. `.streamlit/config.toml` binds the server to `localhost` only (not reachable from other devices) and sets light and dark themes.
Held-out proteins load in about 10 s; the first pasted sequence also loads PyTorch and ESM-2 (about 30-45 s once), later ones take seconds.
Seven pages behind a sidebar:
- **Home Dashboard:** the held-out headline numbers (MCC, PR-AUC, precision, recall), the distribution of predicted probabilities over every held-out
  residue (which shows why the useful cut-off 0.23 sits far below 0.5), the three DeepPPISP sets behind the benchmark, and what has been predicted so far.
- **PPI Prediction:** a FASTA box with a live residue count (20 to 1500 residues, 20 standard amino acids, up to 5 records), an "Upload FASTA file" picker, a
  "Use example" button (ubiquitin) and a picker for the 70 held-out test proteins, whose experimentally known answer is then shown next to the prediction.
  A threshold control states the precision and recall that cut-off buys. Invalid input is reported next to the box.
- **Prediction Results:** interaction probability, classification and confidence as three tiles - the probability *is* the confidence, so no second score is
  invented; "high" is stated on the page as twice the cut-off. Then a residue map (rows of 30 coloured tiles: darker = more likely, ink ring = flagged, rust
  underline = real interface), the probability along the chain, the top five hotspots and a CSV export of every residue.
- **Visualization:** the prediction painted on the crystal structure (3Dmol.js, bundled in `app/viewer3d/`, data in `results/demo_structures.json.gz`) for a
  held-out protein, with Prediction / Real interface / Both views and hover linked to the residue tiles. A pasted sequence has no structure, so that page
  falls back to the chain view and says why.
- **Model Performance:** accuracy, precision, recall, F1, MCC and ROC-AUC, the ROC and precision-recall curves over every held-out residue, the confusion
  matrix at the chosen cut-off, precision/recall and MCC against the cut-off, and the demo against the research model on the same proteins.
- **SHAP Explainability:** the share each feature family carries across all held-out residues, the pipeline in five steps, and - for one residue of the
  current prediction - the exact per-family contributions in log-odds, which add to the starting point to give that residue's own score.
- **Prediction History:** every run, saved to `results/prediction_history.json` (last 50, untracked), reloadable without rescoring.
- **Design:** the "PPI-Bench" Material 3 palette (primary teal #005C55, tertiary rust) with Archivo headlines, Reddit Sans body text and Source Code Pro
  residues. Teal means what the model says, rust what experiments say; the two data colours pass every dataviz colour-vision check on the light and the dark
  chart surface (`validate_palette.js`), and every text pair is at least 4.5:1 in both themes. Colours resolve with CSS `light-dark()`, so a theme switch updates
  the page instantly, and a tiny hidden hook reruns the app once so the charts redraw. Keyboard focus is visible, buttons are at least 44 px tall, and motion is
  off for reduced-motion users.
- Model: `models/demo_model_S.json` = sequence-only features (ESM-2 150M embedding + chain composition + log length + relative position, 662 features). It needs no PSSM / DSSP, so it can score any new sequence.
  Held-out test: MCC 0.26, PR-AUC 0.40, precision 0.41, recall 0.39 at the default threshold 0.23 (chosen on validation proteins).
  **The demo model deliberately does not use RSA**: RSA needs a structure and the app scores a pasted sequence. The research model is now
  clearly ahead of it (MCC 0.371 vs 0.273), which is a limitation of the deployable model, not of the method.
  The app reads the language-model size from `models/demo_model_S_meta.json`; the first pasted sequence loads ESM-2 150M (about 40-60 s once).
- Tests: `tests/test_inference.py` (features identical to training, fresh ESM embedding equals the cached one), `tests/test_app.py` (renders all seven pages headlessly,
  runs a benchmark protein and checks the tiles against the stored probabilities, checks the confusion matrix against the held-out file and that the SHAP
  bars add up to the residue's score, checks that choices survive moving between pages, saves and reopens a history record, and pastes ubiquitin end to end).
  A bug caught on the way: contributions used all stored trees while predictions stop at the early-stopping iteration (error 0.6 log-odds); fixed and checked (additivity error 6e-6).
- Limits stated in the app: research prototype; partner-independent; short proteins score higher on average (size prior, see the SHAP section), so many residues can be flagged in a short chain (ubiquitin: 27 of 76);
  the threshold is a starting point, not a truth. Not for clinical or experimental decisions.

## Verified facts about the data
| Item | Value |
|---|---|
| Proteins / residues / positives | 422 / 88,040 / 13,536 |
| Positive rate | 15.4% pooled (Dset_72 10.6%, Dset_186 15.2%, PDBset_164 18.1%) |
| Split (DeepPPISP lists, protein-level) | 352 train / 70 test proteins, 0 overlap; positives 14.7% train vs **19.8% test** |
| Sequence encoding | ints → `ACDEFGHIKLMNPQRSTVWY` (DeepPPISP `utils/config.py`) |
| PSSM column order | BLAST order `ARNDCQEGHILKMFPSTWYV` (native residue is row-argmax for 64% of residues) |
| DSSP | 9-column one-hot (one state never occurs, 649 residues all-zero). **No RSA in the data** — every row sums to 1, so there is no accessibility value in the pickles. |
| RSA | **Not in the data; computed** by `src/compute_rsa.py` from 223 PDB entries (Shrake-Rupley on the unbound chains, Tien et al. maxASA). 100% residue coverage, alignment identity 0.9992, median RSA 0.227. |
| Protein lengths | min 39, median 165, max 2000; 14 proteins > 500, only 1 > 1022 (ESM-2 limit) |

## DSSP alignment
46/422 proteins have a DSSP array whose length differs from the sequence (32 longer, 14 shorter,
up to 15). DSSP has no residue identity, so `src/audit_dssp_alignment.py` fits P(DSSP | aa, PSSM)
on the 376 length-matched proteins and scores every offset. A shift is applied only when it beats
offset 0 by > 0.02 mean log-likelihood (noise level on matched proteins: mean 0.005, p90 0.015):
**17 proteins shifted**, others keep DeepPPISP's rule (first N rows, zero-pad). Padded residues are
flagged in `dssp_missing`. This is a heuristic; treat DSSP for those 46 proteins as slightly noisy.

## Layout
```
data_cache/            raw DeepPPISP pickles (do not modify)
data/processed/        residues.parquet (1 row / residue), proteins.csv, rsa.parquet, esm2_{35M,150M,650M}.npy
data/pdb/              mmCIF entries downloaded for RSA (223 files, not in version control)
configs/dssp_shifts.csv  per-protein DSSP offset
src/                   data_loading.py, audit_dssp_alignment.py, eda.py, features.py, evaluate.py, baseline_xgboost.py,
                       baseline_diagnostics.py, embed_esm.py, feature_set_comparison.py,
                       balancing.py, balancing_comparison.py, balancing_summary.py,
                       compute_rsa.py, upgrade_comparison.py,
                       model_utils.py, tune_hyperparameters.py, final_evaluation.py, explain_shap.py, per_protein_ranking.py, inference.py, demo_assets.py
app/                   streamlit_app.py (demo), viewer3d/ (bundled 3Dmol.js component)
tests/                 test_data_loading.py, test_features_metrics.py, test_balancing.py, test_final_models.py, test_inference.py, test_app.py
results/               audit JSON/CSV, figures/, demo_structures.json.gz, prediction_history.json (untracked)
```
