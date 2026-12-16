"""Train and SAVE deployable models under the reference paper's protocol (random residue 80/20).

Produces, next to the existing protein-split models (which are left untouched):
  models/final_model_F_paper.json  + _meta.json   fused: ESM-2 150M + RSA + window + global
  models/demo_model_S_paper.json   + _meta.json   sequence-only: ESM-2 150M + composition/len/pos
  results/paper_split_evaluation.json             3-seed metrics for both
  results/paper_split_test_predictions.parquet    per-residue probabilities on the held-out 20%
  results/paper_split_threshold_curve.csv         metric-vs-threshold curve for the app

Every meta file carries "split": "random_residue_80_20" and a "comparable_to" note, so the app
can never show these numbers beside the protein-level ones without saying which is which.

The threshold is chosen on a validation slice of the TRAINING half, never on test.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

PPI = Path("/mnt/project-files/PPI")
sys.path.insert(0, str(PPI / "src"))
from evaluate import best_mcc_threshold, metrics_at, trivial_baseline  # noqa: E402
from final_evaluation import names_for  # noqa: E402
from model_utils import CTX_HALVES, ESM_SIZE, USE_RSA, load_sets, make_model  # noqa: E402

DEFAULT = dict(max_depth=9, min_child_weight=5, subsample=1.0, colsample_bytree=0.5,
               reg_lambda=1.0, reg_alpha=0.001, gamma=0.0, spw="none")
ESM_MODELS = {"35M": "facebook/esm2_t12_35M_UR50D", "150M": "facebook/esm2_t30_150M_UR50D",
              "650M": "facebook/esm2_t33_650M_UR50D"}
SEEDS = [0, 1, 2]
OUT = Path("/home/user/work/out/paper_models")
PAPER = {"accuracy": 0.831, "mcc": 0.305, "f1": 0.459}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    res, sets, y, g, _ = load_sets()
    esm_dim = {"35M": 480, "150M": 640, "650M": 1280}[ESM_SIZE]
    report = {"protocol": "random residue 80/20 (the reference paper's protocol)",
              "paper_reported": PAPER, "esm": ESM_MODELS[ESM_SIZE], "use_rsa": USE_RSA,
              "warning": "These numbers are NOT comparable with the project's protein-level split. "
                         "Residues of the same protein appear in both halves, which inflates every metric "
                         "(measured: +0.114 MCC for the same model). Always report both.",
              "configs": {}}
    preds = res[["protein_id", "position", "aa", "label"]].copy()
    keep_idx = None

    for name, sname, stem in [("F_paper", "F", "final_model_F_paper"), ("S_paper", "S", "demo_model_S_paper")]:
        X = sets[sname]
        runs, plist, tlist, saved = [], [], [], None
        for seed in SEEDS:
            t0 = time.time()
            idx = np.arange(len(y))
            tr_all, te = train_test_split(idx, test_size=0.2, random_state=seed, stratify=y)
            tr, va = train_test_split(tr_all, test_size=0.15, random_state=seed, stratify=y[tr_all])
            m = make_model(DEFAULT, y[tr], seed=seed)
            m.fit(X[tr], y[tr], eval_set=[(X[va], y[va])], verbose=False)
            thr = best_mcc_threshold(y[va], m.predict_proba(X[va])[:, 1])
            pte = m.predict_proba(X[te])[:, 1]
            r = metrics_at(y[te], pte, thr)
            r.update(seed=seed, best_iteration=int(m.best_iteration), seconds=round(time.time() - t0, 1))
            runs.append(r); tlist.append(thr)
            if seed == SEEDS[0]:
                saved, keep_idx = (m, te, thr), te
                full = np.full(len(y), np.nan, dtype=np.float32)
                full[te] = pte
                preds[f"prob_{name}"] = full
            print(f"[{name} seed {seed}] {r['seconds']:5.0f}s thr {thr:.2f} acc {r['accuracy']:.3f} "
                  f"mcc {r['mcc']:.3f} f1 {r['f1']:.3f} prauc {r['pr_auc']:.3f}", flush=True)

        m, te, thr = saved
        m.save_model(str(OUT / f"{stem}.json"))
        df = pd.DataFrame([{k: v for k, v in r.items() if isinstance(v, float)} for r in runs])
        mean = {c: round(float(df[c].mean()), 4) for c in df.columns}
        std = {c: round(float(df[c].std(ddof=0)), 4) for c in df.columns}
        meta = {
            "config": name, "feature_set": sname, "n_features": int(X.shape[1]),
            "feature_names": names_for(sname, esm_dim, CTX_HALVES, USE_RSA),
            "esm_model": ESM_MODELS[ESM_SIZE], "esm_size": ESM_SIZE,
            "use_rsa": bool(USE_RSA and sname != "S"), "esm_dim": esm_dim,
            "context_halves": list(CTX_HALVES), "params": DEFAULT,
            "best_iteration": int(m.best_iteration), "threshold": thr, "seed": SEEDS[0],
            "split": "random_residue_80_20",
            "trained_on": "80% of all 88,040 residues from all 422 proteins, chosen at random "
                          "(the reference paper's protocol); 15% of that held out for early stopping "
                          "and for the threshold",
            "comparable_to": "Kulkarni et al. 2025 (same protocol). NOT comparable to this project's "
                             "protein-level models (final_model_F.json / demo_model_S.json), which are "
                             "trained on 352 whole proteins and tested on 70 completely unseen ones.",
            "inflation_vs_protein_split_mcc": 0.114,
            "test_metrics_at_threshold": runs[0],
            "mean_over_seeds": mean, "std_over_seeds": std,
        }
        (OUT / f"{stem}_meta.json").write_text(json.dumps(meta, indent=2))
        report["configs"][name] = {"set": sname, "n_features": int(X.shape[1]), "runs": runs,
                                   "mean": mean, "std": std, "threshold": thr,
                                   "beats_paper": {k: bool(mean[k] > PAPER[k]) for k in PAPER}}
        print(f"=== {name}: acc {mean['accuracy']:.3f} mcc {mean['mcc']:.3f} f1 {mean['f1']:.3f} "
              f"prauc {mean['pr_auc']:.3f}", flush=True)

    sub = preds.loc[keep_idx].dropna(subset=["prob_F_paper"]).reset_index(drop=True)
    sub.to_parquet(OUT / "paper_split_test_predictions.parquet", index=False)
    yv = sub.label.to_numpy()
    rows = []
    for t in np.round(np.arange(0.02, 0.91, 0.01), 2):
        for col in ("prob_F_paper", "prob_S_paper"):
            if col in sub:
                mm = metrics_at(yv, sub[col].to_numpy(), float(t))
                rows.append({"model": col.replace("prob_", ""), **{k: round(v, 5) for k, v in mm.items()}})
    pd.DataFrame(rows).to_csv(OUT / "paper_split_threshold_curve.csv", index=False)
    report["trivial_baseline_on_test"] = trivial_baseline(yv)
    report["n_test_residues"] = int(len(sub))
    (OUT / "paper_split_evaluation.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report["configs"]["F_paper"]["beats_paper"], indent=2))
    print("saved to", OUT)


if __name__ == "__main__":
    main()
