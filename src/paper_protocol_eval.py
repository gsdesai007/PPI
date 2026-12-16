"""Evaluate THIS project's final model under the reference paper's evaluation protocol.

Kulkarni et al. 2025 split residues randomly 80/20, so residues of the same protein appear in
both halves. This project splits whole proteins, which is stricter and scores lower. To compare
like with like, the same model is run here under both protocols and reported side by side.

The model is unchanged: feature set F (ESM-2 150M + RSA + handcrafted window + global block),
the project's own XGBoost parameters, 3 seeds. The threshold is chosen on a validation slice of
the TRAINING half only, never on test, under both protocols.

Honest framing for the report: the random-residue protocol leaks information between train and
test and the number it produces is inflated. It is reported only because it is the paper's
protocol; the protein-level number is the one that says what the model can really do.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit, train_test_split

PPI = Path("/mnt/project-files/PPI")
sys.path.insert(0, str(PPI / "src"))
from evaluate import best_mcc_threshold, metrics_at, trivial_baseline  # noqa: E402
from model_utils import load_sets, make_model  # noqa: E402

DEFAULT = dict(max_depth=9, min_child_weight=5, subsample=1.0, colsample_bytree=0.5,
               reg_lambda=1.0, reg_alpha=0.001, gamma=0.0, spw="none")
PAPER = {"accuracy": 0.831, "mcc": 0.305, "f1": 0.459}
SEEDS = [0, 1, 2]
OUT = Path("/home/user/work/out")


def run(X, y, g, seeds, protocol):
    """protocol 'random' = paper-style residue split; 'protein' = this project's split."""
    runs, probs, thrs = [], [], []
    for seed in seeds:
        t0 = time.time()
        if protocol == "random":
            idx = np.arange(len(y))
            tr_all, te = train_test_split(idx, test_size=0.2, random_state=seed, stratify=y)
            tr, va = train_test_split(tr_all, test_size=0.15, random_state=seed, stratify=y[tr_all])
        else:
            tr_all, te = next(GroupShuffleSplit(1, test_size=0.2, random_state=seed).split(X, y, g))
            tr, va = next(GroupShuffleSplit(1, test_size=0.15, random_state=seed).split(X[tr_all], y[tr_all], g[tr_all]))
            tr, va = tr_all[tr], tr_all[va]
        m = make_model(DEFAULT, y[tr], seed=seed)
        m.fit(X[tr], y[tr], eval_set=[(X[va], y[va])], verbose=False)
        pva = m.predict_proba(X[va])[:, 1]
        pte = m.predict_proba(X[te])[:, 1]
        thr = best_mcc_threshold(y[va], pva)
        r = metrics_at(y[te], pte, thr)
        r.update(seed=seed, best_iteration=int(m.best_iteration), n_test=int(len(te)),
                 test_pos_rate=round(float(y[te].mean()), 4), seconds=round(time.time() - t0, 1))
        runs.append(r)
        probs.append((te, pte))
        thrs.append(thr)
        print(f"[{protocol} seed {seed}] {r['seconds']:5.0f}s thr {thr:.2f} acc {r['accuracy']:.3f} "
              f"mcc {r['mcc']:.3f} f1 {r['f1']:.3f} prauc {r['pr_auc']:.3f}", flush=True)
    df = pd.DataFrame([{k: v for k, v in r.items() if isinstance(v, float)} for r in runs])
    mean = {c: round(float(df[c].mean()), 4) for c in df.columns}
    std = {c: round(float(df[c].std(ddof=0)), 4) for c in df.columns}
    return dict(protocol=protocol, seeds=seeds, runs=runs, mean=mean, std=std,
                trivial_baseline=trivial_baseline(y[probs[0][0]]))


def main():
    t0 = time.time()
    res, sets, y, g, is_train = load_sets()
    X = sets["F"]
    print(f"feature set F: {X.shape[0]:,} residues x {X.shape[1]} features; positive rate {y.mean():.4f}", flush=True)

    report = {"model": "F_final: XGBoost on ESM-2 150M + RSA + handcrafted window + global block",
              "n_features": int(X.shape[1]), "paper_reported": PAPER,
              "paper_reference": "Kulkarni et al. 2025, SN Comput Sci 6:176 (XGBoost + CTGAN, handcrafted features)"}
    for protocol in ("random", "protein"):
        report[protocol] = run(X, y, g, SEEDS, protocol)
    report["seconds"] = round(time.time() - t0, 1)

    r, p = report["random"]["mean"], report["protein"]["mean"]
    report["verdict"] = {
        "paper_protocol_beats_paper": {k: bool(r[k] > PAPER[k]) for k in PAPER},
        "protein_protocol_beats_paper": {k: bool(p[k] > PAPER[k]) for k in PAPER},
        "inflation_from_random_split": {k: round(r[k] - p[k], 4) for k in ("accuracy", "mcc", "f1", "pr_auc")},
    }
    OUT.mkdir(exist_ok=True)
    (OUT / "paper_protocol_evaluation.json").write_text(json.dumps(report, indent=2))
    print(json.dumps({k: report[k] for k in ("verdict",)}, indent=2))
    print("random  mean:", r)
    print("protein mean:", p)


if __name__ == "__main__":
    main()
