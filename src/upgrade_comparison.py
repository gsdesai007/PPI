"""A/B comparison of feature-set upgrades on the SAME protein-level split as final_evaluation.py.

Every arm uses the identical protocol as the final model: train on the 352 training proteins (85% fit,
15% protein hold-out for early stopping and for the MCC-optimal threshold), test on the 70 held-out
proteins, several seeds, then a seed-probability ensemble with a paired protein-level bootstrap.
The test proteins never influence training, early stopping or thresholds, and the split stays
protein-level throughout — no random residue split anywhere.

An arm is  <name>=<feature set>[,rsa][,esm=<35M|150M|650M>]  e.g.
  python -X utf8 src/upgrade_comparison.py --tag rsa \
      --arm F_150M=F --arm F_150M_rsa=F,rsa --arm H=H --arm H_rsa=H,rsa
  python -X utf8 src/upgrade_comparison.py --tag esm650 \
      --arm F_150M=F --arm F_650M=F,esm=650M

The FIRST arm is the reference: paired differences are reported as every other arm minus the first.
Writes results/upgrade_<tag>.json and results/upgrade_<tag>.md.
"""
from __future__ import annotations

import argparse
import json
import time

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

from evaluate import best_mcc_threshold, metrics_at
from model_utils import load_sets, make_model, protein_bootstrap, root

DEFAULT = dict(max_depth=9, min_child_weight=5, subsample=1.0, colsample_bytree=0.5,
               reg_lambda=1.0, reg_alpha=0.001, gamma=0.0, spw="none")
METRICS = ("accuracy", "precision", "recall", "f1", "mcc", "pr_auc")


def parse_arm(spec: str) -> tuple[str, dict]:
    name, _, rhs = spec.partition("=")
    parts = [p.strip() for p in rhs.split(",") if p.strip()]
    if not parts or parts[0] not in ("H", "F", "S"):
        raise SystemExit(f"arm {spec!r}: first part must be the feature set H, F or S")
    cfg = {"set": parts[0], "use_rsa": False, "esm": None}
    for p in parts[1:]:
        if p == "rsa":
            cfg["use_rsa"] = True
        elif p.startswith("esm="):
            cfg["esm"] = p.split("=", 1)[1]
        else:
            raise SystemExit(f"arm {spec!r}: unknown option {p!r}")
    return name, cfg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", action="append", required=True, help="name=SET[,rsa][,esm=SIZE]")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--tag", required=True)
    ap.add_argument("--params", default="", help="path to a best_params_*.json; default = the project's baseline parameters")
    a = ap.parse_args()

    params = DEFAULT
    if a.params:
        params = json.loads(open(a.params, encoding="utf-8").read())["best_params"]
    arms = [parse_arm(s) for s in a.arm]
    if len({n for n, _ in arms}) != len(arms):
        raise SystemExit("arm names must be unique")

    # The feature matrices are large (hundreds of MB each), so only the arm currently being fitted
    # is kept in memory; consecutive arms that share (esm, use_rsa) reuse it.
    cache: dict[tuple, tuple] = {}
    out = {"tag": a.tag, "seeds": a.seeds, "params": params, "reference_arm": arms[0][0], "arms": {}}
    probs, thrs = {}, {}
    y = g = is_train = None

    for name, cfg in arms:
        key = (cfg["esm"], cfg["use_rsa"])
        if key not in cache:
            cache.clear()
            cache[key] = load_sets(esm_name=cfg["esm"], use_rsa=cfg["use_rsa"])
        res, sets, y, g, is_train = cache[key]
        X = sets[cfg["set"]]
        Xtr, Xte = X[is_train], X[~is_train]
        yt, gt, yte = y[is_train], g[is_train], y[~is_train]

        runs, plist, tlist = [], [], []
        for seed in a.seeds:
            t0 = time.time()
            tr, va = next(GroupShuffleSplit(1, test_size=0.15, random_state=seed).split(Xtr, yt, gt))
            m = make_model(params, yt[tr], seed=seed)
            m.fit(Xtr[tr], yt[tr], eval_set=[(Xtr[va], yt[va])], verbose=False)
            thr = best_mcc_threshold(yt[va], m.predict_proba(Xtr[va])[:, 1])
            pte = m.predict_proba(Xte)[:, 1]
            mt = metrics_at(yte, pte, thr)
            runs.append({"seed": seed, "best_iteration": int(m.best_iteration), "thr": thr, "test": mt})
            plist.append(pte); tlist.append(thr)
            print(f"[{name} seed {seed}] {time.time()-t0:4.0f}s iters {m.best_iteration:4d} thr {thr:.2f}  "
                  f"mcc {mt['mcc']:.3f} prauc {mt['pr_auc']:.3f} f1 {mt['f1']:.3f} acc {mt['accuracy']:.3f}", flush=True)
        df = pd.DataFrame([r["test"] for r in runs])
        probs[name], thrs[name] = np.mean(plist, axis=0), float(np.mean(tlist))
        ens = metrics_at(yte, probs[name], thrs[name])
        out["arms"][name] = {**cfg, "n_features": int(X.shape[1]), "runs": runs,
                             "mean_std": {c: {"mean": float(df[c].mean()), "std": float(df[c].std(ddof=0))} for c in df.columns},
                             "ensemble": ens, "ensemble_threshold": thrs[name]}
        print(f"=== {name} ({X.shape[1]} features): per-seed MCC {df['mcc'].mean():.3f}±{df['mcc'].std(ddof=0):.3f} "
              f"PR-AUC {df['pr_auc'].mean():.3f}±{df['pr_auc'].std(ddof=0):.3f} | ensemble MCC {ens['mcc']:.3f} "
              f"PR-AUC {ens['pr_auc']:.3f} F1 {ens['f1']:.3f} acc {ens['accuracy']:.3f}", flush=True)

    # paired bootstrap: reference arm first, so differences read "reference - other"; we invert them
    order = [n for n, _ in arms]
    yte, gte = y[~is_train], g[~is_train]
    ci, diffs = protein_bootstrap(yte, {k: probs[k] for k in order}, gte, {k: thrs[k] for k in order}, n_boot=1000)
    out["bootstrap_95ci"] = ci
    out["paired_differences_vs_reference"] = {
        k.split(" - ")[1]: {m: {"mean": -d[m]["mean"], "ci": (-d[m]["ci"][1], -d[m]["ci"][0]),
                               "p_better_than_reference": 1.0 - d[m]["p_better"]}
                            for m in ("mcc", "pr_auc")}
        for k, d in diffs.items()}

    ref = order[0]
    lines = [f"# Upgrade comparison: {a.tag}", "",
             f"Protocol: protein-level split (352 train / 70 test proteins), seeds {a.seeds}, "
             f"XGBoost {('tuned' if a.params else 'baseline')} parameters, MCC-optimal threshold chosen on a 15% "
             f"protein hold-out of the training set. Reference arm: `{ref}`.", "",
             "| arm | features | accuracy | precision | recall | F1 | MCC | PR-AUC |", "|---|---|---|---|---|---|---|---|"]
    for n in order:
        e, ms = out["arms"][n]["ensemble"], out["arms"][n]["mean_std"]
        lines.append(f"| {'**' + n + '**' if n == ref else n} | {out['arms'][n]['n_features']} | {e['accuracy']:.3f} | "
                     f"{e['precision']:.3f} | {e['recall']:.3f} | {e['f1']:.3f} | {e['mcc']:.3f} | {e['pr_auc']:.3f} |")
    lines += ["", "Seed-ensemble values above. Per-seed mean±std:", "",
              "| arm | MCC | PR-AUC |", "|---|---|---|"]
    for n in order:
        ms = out["arms"][n]["mean_std"]
        lines.append(f"| {n} | {ms['mcc']['mean']:.3f}±{ms['mcc']['std']:.3f} | {ms['pr_auc']['mean']:.3f}±{ms['pr_auc']['std']:.3f} |")
    lines += ["", f"Paired protein-level bootstrap (1000 resamples of the 70 test proteins), each arm minus `{ref}`:", "",
              "| arm | ΔMCC | 95% CI | P(better) | ΔPR-AUC | 95% CI | P(better) |", "|---|---|---|---|---|---|---|"]
    for n, d in out["paired_differences_vs_reference"].items():
        lines.append(f"| {n} | {d['mcc']['mean']:+.3f} | {d['mcc']['ci'][0]:+.3f}..{d['mcc']['ci'][1]:+.3f} | "
                     f"{d['mcc']['p_better_than_reference']:.2f} | {d['pr_auc']['mean']:+.3f} | "
                     f"{d['pr_auc']['ci'][0]:+.3f}..{d['pr_auc']['ci'][1]:+.3f} | {d['pr_auc']['p_better_than_reference']:.2f} |")
    lines += ["", "A 95% CI that contains 0 means the change is not distinguishable from noise on this test set."]

    (root / "results" / f"upgrade_{a.tag}.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    (root / "results" / f"upgrade_{a.tag}.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n" + "\n".join(lines[3:]))


if __name__ == "__main__":
    main()
