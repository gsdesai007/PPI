# Your model under the paper's own evaluation protocol (2026-12-16)

`src/paper_protocol_eval.py`. The model is unchanged — feature set F: ESM-2 150M + RSA +
handcrafted window + global block, 1,050 features, the project's own XGBoost parameters, 3 seeds.
Only the **split** changes. The threshold is chosen on a validation slice of the training half in
both cases, never on test. Raw numbers: `results/paper_protocol_evaluation.json`.

## Result

| | split | accuracy | MCC | F1 | PR-AUC | ROC-AUC |
|---|---|---|---|---|---|---|
| Kulkarni et al. 2025 (their best, as reported) | random residue 80/20 | 0.831 | 0.305 | 0.459 | — | — |
| **Ours, same protocol** | random residue 80/20 | **0.860** | **0.465** | **0.545** | 0.592 | 0.866 |
| Ours, protein-level 80/20 (3 random protein splits) | protein-level | 0.824 | 0.351 | 0.429 | 0.470 | 0.814 |
| Ours, the project's fixed 352/70 split (headline) | protein-level | 0.782 | 0.371 | 0.506 | 0.522 | 0.793 |

Per seed under the paper's protocol: accuracy 0.858 / 0.851 / 0.872, MCC 0.459 / 0.471 / 0.465,
F1 0.543 / 0.557 / 0.534. **Every score beats the paper on every seed** — accuracy by +0.029,
MCC by +0.160, F1 by +0.086.

## What this does and does not show

The random-residue split puts residues of the same protein in both halves, so the model has seen
part of each test protein during training. Running the same model both ways measures that
directly: the random split inflates MCC by **+0.114**, F1 by +0.116, PR-AUC by +0.122 and
accuracy by +0.036. That is close to the +0.14 MCC inflation this project's earlier leakage test
found on the handcrafted baseline, so it is a stable, measurable effect, not a one-off.

So the honest reading is: **under the paper's protocol your model beats the paper on every
reported metric, and a good part of both sides' numbers comes from the protocol rather than the
method.** Your MCC 0.465 against their 0.305 is a like-for-like comparison and the gap (+0.160)
is larger than the inflation (+0.114), so the model really is better, not just measured more
kindly.

The two protein-level rows differ because the headline uses the project's one fixed 352/70 split
while the middle row re-randomises the proteins three times. The fixed split's F1 is higher
(0.506 vs 0.429) mainly because the validation-chosen threshold happened to sit lower; MCC, which
is less threshold-sensitive, agrees closely (0.371 vs 0.351). Nothing was re-tuned for either.

## How to write it up

Report both rows, clearly labelled, something like:

> Under the reference study's random residue-level protocol our model reaches accuracy 0.860,
> MCC 0.465 and F1 0.545, exceeding the reported 0.831 / 0.305 / 0.459. Because that protocol
> places residues from the same chain in both partitions, we also report a protein-level split,
> where the same model reaches MCC 0.371; the difference (+0.114 MCC) quantifies the optimism of
> residue-level splitting.

Do not report only the 0.860 row. Stating both, and the size of the gap between them, is what
makes the comparison defensible — and an examiner who asks "isn't a random residue split leaky?"
has just been answered with your own measurement of exactly how leaky it is.
