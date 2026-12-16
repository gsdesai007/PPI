# One merged PPI dataset

Built 2026-12-16 by `src/merge_datasets.py` from everything in `data/external/` plus the
project's own 422 DeepPPISP chains. Nothing is dropped and no sequence is altered; duplicates
are flagged, not removed.

## Files
| file | what it is |
|---|---|
| `data/processed/ppi_all_datasets.csv.gz` | the dataset: one row per chain, with `sequence` and a 0/1 `labels` string of the same length |
| `data/processed/ppi_all_datasets_index.csv` | the same rows without the two long strings, for quick browsing |
| `results/ppi_all_datasets_summary.json` | per-source counts, written by the script |

## Columns
`dataset`, `subset`, `entry_id`, `id_type`, `length`, `n_pos`, `pos_rate`, `seq_sha1`,
`sequence`, `labels`, and the duplicate bookkeeping: `dup_group` (shared by identical
sequences), `dup_n`, `in_deepppisp`, `overlaps_test70`, `is_representative` (exactly one row
per identical sequence, preferring the project's own copy).

## What is in it
14,215 entries, 11,540 unique sequences, 3,144,458 residues (2,662,023 once duplicates are
collapsed), 391,049 of them binding — 14.7% positive, close to the 422-protein rate.

| source | entries | residues | positive rate |
|---|---|---|---|
| ispred / Training_Set | 6,066 | 1,757,296 | 16.3% |
| sppider / peptide | 3,650 | 543,710 | 9.9% |
| sppider / receptor | 2,390 | 352,655 | 9.4% |
| ispred / Dset448 (blind) | 448 | 116,500 | 13.6% |
| ispred / Dset355 (blind) | 355 | 95,940 | 11.9% |
| graphppis / Train_335 | 335 | 66,366 | 15.6% |
| graphppis / Test_315 | 315 | 65,331 | 14.3% |
| graphppis / Test_60 | 60 | 13,144 | 15.8% |
| graphppis / UBtest_31 | 31 | 6,654 | 12.6% |
| ispred / Homo_TE | 95 | 24,766 | 22.5% |
| ispred / Hetero_TE | 48 | 14,056 | 9.3% |
| deepppisp (the project's 422) | 422 | 88,040 | 15.6% |

## Overlap with the project's 422 — read this before evaluating on any of it
Matching is by exact sequence, so these are the same chains, not merely similar ones.

| external subset | clean | in the 352 training proteins | in the 70 held-out test proteins |
|---|---|---|---|
| graphppis / Test_60 | 0 | 50 | 10 |
| graphppis / Train_335 | 17 | 265 | 53 |
| graphppis / UBtest_31 | 23 | 8 | 0 |
| ispred / Hetero_TE | 0 | 44 | 4 |
| ispred / Dset355 | 350 | 4 | 1 |
| ispred / Dset448 | 443 | 4 | 1 |
| graphppis / Test_315 | 315 | 0 | 0 |
| ispred / Homo_TE | 95 | 0 | 0 |
| ispred / Training_Set | 6,066 | 0 | 0 |
| sppider / peptide | 3,650 | 0 | 0 |
| sppider / receptor | 2,389 | 0 | 1 |

**GraphPPIS Test_60 is useless as an external test set here: every one of its 60 chains is
already in the project's data, and 50 of them were trained on.** Hetero_TE is the same.
GraphPPIS Test_315, ISPRED Homo_TE, and ISPRED Dset355/Dset448 (minus the handful of matches,
which `overlaps_test70` and `in_deepppisp` let you filter) are the honest external sets.

Caveat: exact-sequence matching catches identical chains only. Homologues at 25–90% identity
are certainly present across these sets and are not detected here; a CD-HIT or MMseqs2
clustering pass would be needed for a redundancy-free split.

## What this dataset cannot do yet
Only the sequence-only demo model can score these entries. The headline model (MCC 0.371) also
needs PSSM, DSSP and RSA, which require a PSI-BLAST run and a PDB structure per chain —
neither exists for the external entries, and the UniProt-keyed ISPRED and SPPIDER entries have
no single PDB chain to take a structure from. Scoring any of this also needs ESM-2 embeddings
computed first, which is hours of CPU time for 11,540 sequences.
