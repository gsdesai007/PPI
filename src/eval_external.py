"""Score the existing sequence-only demo model on the CLEAN external datasets.

Clean = present in ppi_all_datasets.csv.gz, not a duplicate of any of the project's 422 chains
(in_deepppisp == False), and made only of the 20 standard amino acids.

Nothing is fitted here. The model and its threshold (0.23) come from models/demo_model_S*.json,
chosen on the project's own training proteins, so these numbers are a genuine held-out test.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score, matthews_corrcoef, roc_auc_score

PPI = Path("/mnt/project-files/PPI")
sys.path.insert(0, str(PPI / "src"))
from data_loading import AA  # noqa: E402
from inference import features_S  # noqa: E402
from embed_esm import MODELS, embed_sequence  # noqa: E402

SETS = ["graphppis/Test_315", "ispred/Homo_TE", "ispred/Dset355", "ispred/Dset448"]
OUT = Path("/home/user/work/out")


def metrics(y, p, thr):
    yh = (p >= thr).astype(int)
    tp = int(((yh == 1) & (y == 1)).sum()); fp = int(((yh == 1) & (y == 0)).sum())
    fn = int(((yh == 0) & (y == 1)).sum()); tn = int(((yh == 0) & (y == 0)).sum())
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    return dict(
        n=int(len(y)), pos_rate=round(float(y.mean()), 4), threshold=thr,
        accuracy=round((tp + tn) / len(y), 4), precision=round(prec, 4), recall=round(rec, 4),
        f1=round(2 * prec * rec / (prec + rec), 4) if prec + rec else 0.0,
        mcc=round(float(matthews_corrcoef(y, yh)), 4),
        roc_auc=round(float(roc_auc_score(y, p)), 4),
        pr_auc=round(float(average_precision_score(y, p)), 4),
        tp=tp, fp=fp, fn=fn, tn=tn,
    )


def bootstrap_mcc(df, thr, n=1000, seed=0):
    """95% CI over PROTEINS, the unit the paper-level claim is about."""
    rng = np.random.default_rng(seed)
    groups = [g for _, g in df.groupby("entry_id", sort=False)]
    out = []
    for _ in range(n):
        pick = rng.integers(0, len(groups), len(groups))
        s = pd.concat([groups[i] for i in pick])
        yh = (s.p.to_numpy() >= thr).astype(int)
        if yh.sum() and (1 - yh).sum():
            out.append(matthews_corrcoef(s.y.to_numpy(), yh))
    return [round(float(np.percentile(out, 2.5)), 4), round(float(np.percentile(out, 97.5)), 4)]


def main():
    torch.set_num_threads(4)
    df = pd.read_csv(OUT / "ppi_all_datasets.csv.gz", dtype={"labels": str, "sequence": str})
    df["src"] = df.dataset + "/" + df.subset
    sel = df[df.src.isin(SETS) & ~df.in_deepppisp].copy()
    ok = sel.sequence.apply(lambda s: set(s) <= set(AA))
    dropped = sel[~ok]
    sel = sel[ok]
    print(f"{len(sel)} proteins, {int(sel.length.sum())} residues; dropped {len(dropped)} with non-standard letters", flush=True)

    meta = json.loads((PPI / "models/demo_model_S_meta.json").read_text())
    import xgboost as xgb
    model = xgb.XGBClassifier()
    model.load_model(str(PPI / "models/demo_model_S.json"))
    thr = float(meta["threshold"])
    halves = tuple(meta.get("context_halves", []))

    from transformers import AutoTokenizer, EsmModel
    name = MODELS[meta["esm_size"]]
    tok = AutoTokenizer.from_pretrained(name)
    esm = EsmModel.from_pretrained(name, add_pooling_layer=False).eval()

    rows, t0, done = [], time.time(), 0
    for r in sel.itertuples():
        with torch.no_grad():
            emb = embed_sequence(r.sequence, tok, esm).astype(np.float16).astype(np.float32)
        p = model.predict_proba(features_S(r.sequence, emb, halves))[:, 1]
        rows.append(pd.DataFrame(dict(
            src=r.src, entry_id=r.entry_id, position=np.arange(len(p)),
            y=np.frombuffer(r.labels.encode(), dtype=np.uint8) - ord("0"), p=p)))
        done += 1
        if done % 25 == 0 or done == len(sel):
            el = time.time() - t0
            print(f"{done}/{len(sel)}  {el:.0f}s  eta {el / done * (len(sel) - done):.0f}s", flush=True)

    pred = pd.concat(rows, ignore_index=True)
    pred.to_parquet(OUT / "external_predictions.parquet", index=False)

    report = {"model": "demo_model_S (sequence-only, ESM-2 150M, no RSA)", "threshold": thr,
              "reference_422_test70": meta["test_metrics_at_threshold"], "per_set": {}, "dropped_non_standard": len(dropped)}
    for src, g in pred.groupby("src", sort=False):
        m = metrics(g.y.to_numpy(), g.p.to_numpy(), thr)
        m["proteins"] = int(g.entry_id.nunique())
        m["mcc_ci95_proteins"] = bootstrap_mcc(g, thr)
        report["per_set"][src] = m
    m = metrics(pred.y.to_numpy(), pred.p.to_numpy(), thr)
    m["proteins"] = int(pred.entry_id.nunique())
    m["mcc_ci95_proteins"] = bootstrap_mcc(pred, thr)
    report["all_clean_external"] = m
    report["seconds"] = round(time.time() - t0, 1)

    (OUT / "external_evaluation.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
