# The demo model on external data (2026-12-16)

`src/eval_external.py` scores `models/demo_model_S.json` — the sequence-only model, ESM-2 150M,
no RSA — on the external datasets that do **not** overlap the project's 422 chains. Nothing was
fitted here: the model and its 0.23 cut-off were both chosen on the project's own training
proteins, so this is a genuine held-out test. 1,203 entries, 301,019 residues, 500 seconds.

## Result

| test set | proteins | MCC | MCC 95% CI | PR-AUC | ROC-AUC | accuracy | recall |
|---|---|---|---|---|---|---|---|
| the project's own 70 held-out chains | 70 | **0.258** | — | 0.403 | 0.721 | 0.770 | 0.387 |
| GraphPPIS Test_315 | 315 | 0.228 | 0.203–0.251 | 0.318 | 0.723 | 0.819 | 0.312 |
| ISPRED Dset448 | 443 | 0.165 | 0.144–0.186 | 0.269 | 0.702 | 0.847 | 0.163 |
| ISPRED Dset355 | 350 | 0.165 | 0.139–0.191 | 0.248 | 0.702 | 0.863 | 0.161 |
| ISPRED Homo_TE | 95 | 0.101 | 0.073–0.125 | 0.330 | 0.657 | 0.762 | 0.105 |
| **all of them, deduplicated** | **853** | **0.176** | 0.158–0.189 | 0.287 | 0.695 | 0.839 | 0.188 |

(Dset355 is almost entirely contained in Dset448 — 350 of its 355 chains — so the pooled row
counts each chain once: 853 proteins, 205,838 residues.)

## What it means

**The model generalises worse than its own test set suggests: MCC 0.258 → 0.176.** The drop is
well outside the confidence intervals, so it is real and not sampling noise.

Two different things are going on, and they matter separately:

1. **The ranking still works.** ROC-AUC barely moves (0.721 → 0.695), and on GraphPPIS Test_315
   it is unchanged at 0.723. The model is still putting binding residues above non-binding ones
   on proteins it has never seen, from other labs' datasets.
2. **The cut-off does not transfer.** Recall collapses from 0.387 to 0.188 — the 0.23 threshold
   is far too high for these proteins, so the model simply predicts "not binding" much more
   often. With the threshold re-chosen in hindsight (0.12) the pooled MCC would be 0.207 instead
   of 0.176. That number is NOT reportable as a result, because it was picked by looking at the
   test data; it only shows how much of the loss is calibration rather than ranking.

Homo_TE is the weakest (MCC 0.101) and is also the hardest set: homodimers, 22.5% positive
residues, where the DeepPPISP training data is mostly heterodimeric interfaces.

## For the report

The honest sentence is: *on 853 proteins from three independent datasets the sequence-only model
reaches MCC 0.176 and ROC-AUC 0.695, against MCC 0.258 on the DeepPPISP held-out split.* Many
published PPI-site papers never report a figure like this, so including it is a strength rather
than a weakness — but do not quote only the 0.258 and imply it holds generally.

The headline RSA model (MCC 0.371) could not be tested this way: these entries have no PDB
structure, so no RSA, DSSP or PSSM can be computed for them.
