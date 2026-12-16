"""Samyoga API + static host.

One command runs the whole app:  python api/serve.py
It serves the built React app from web/dist and the JSON API under /api.

Nothing here invents a number. Every metric is read from the files the evaluation scripts
wrote, and every response that carries a metric also carries which split produced it, so the
interface can never show a random-residue figure next to a protein-level one unlabelled.
"""
from __future__ import annotations

import json
import re
import sys
import time
from functools import lru_cache
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
DATA, RESULTS, MODELS = ROOT / "data" / "processed", ROOT / "results", ROOT / "models"
DIST = ROOT / "web" / "dist"
HISTORY = RESULTS / "prediction_history.json"
MAX_HISTORY = 50

SPLITS = {
    "protein": {
        "id": "protein",
        "name": "Protein-level split",
        "short": "strict",
        "description": "70 whole proteins held back; not one of their residues was seen in training. "
                       "This is what a user gets on a brand-new protein.",
        "models": {"fused": "final_model_F", "sequence": "demo_model_S"},
    },
    "paper": {
        "id": "paper",
        "name": "Random residue split",
        "short": "paper protocol",
        "description": "Residues shuffled and split 80/20, so residues of the same protein fall on both "
                       "sides. This is the protocol Kulkarni et al. used. It inflates every metric "
                       "(measured: +0.114 MCC for the same model), and is reported only for comparison.",
        "models": {"fused": "final_model_F_paper", "sequence": "demo_model_S_paper"},
    },
}
PAPER = {"accuracy": 0.831, "mcc": 0.305, "f1": 0.459,
         "citation": "Kulkarni et al., SN Computer Science 6:176 (2025)"}

app = FastAPI(title="Samyoga API", version="1.0")
app.add_middleware(CORSMiddleware, allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
                   allow_methods=["*"], allow_headers=["*"])


# ---------------------------------------------------------------- loading helpers
def _read_json(path: Path, default=None):
    if not path.exists():
        return default
    return json.loads(path.read_text(encoding="utf-8"))


@lru_cache(maxsize=1)
def proteins() -> pd.DataFrame:
    df = pd.read_csv(DATA / "proteins.csv")
    df["dataset"] = df["dset"]
    return df


@lru_cache(maxsize=8)
def model_meta(stem: str) -> dict | None:
    return _read_json(MODELS / f"{stem}_meta.json")


@lru_cache(maxsize=8)
def _xgb(stem: str):
    import xgboost as xgb
    path = MODELS / f"{stem}.json"
    if not path.exists():
        raise HTTPException(503, f"model {stem} is not in models/ — run the training script first")
    m = xgb.XGBClassifier()
    m.load_model(str(path))
    return m


@lru_cache(maxsize=1)
def _esm():
    from inference import load_esm
    meta = model_meta("demo_model_S") or {"esm_size": "150M"}
    return load_esm(meta.get("esm_size", "150M"))


def metrics_for(split: str, kind: str) -> dict:
    """The stored test metrics of one model, with its provenance attached."""
    stem = SPLITS[split]["models"][kind]
    meta = model_meta(stem)
    if not meta:
        return {}
    keys = ("accuracy", "precision", "recall", "f1", "mcc", "roc_auc", "pr_auc")
    stored = meta.get("test_metrics_at_threshold") or {}
    m = {k: round(float(v), 4) for k, v in stored.items() if k in keys}
    mean = meta.get("mean_over_seeds")
    if mean:                       # paper-split models store a 3-seed mean; prefer it
        m.update({k: round(float(v), 4) for k, v in mean.items() if k in keys})
    averaged = bool(mean)
    if split == "protein":
        # The stored metrics are seed 0 alone. The project reports the 3-seed ensemble, so use
        # that here too — otherwise the app would show 0.351 where the write-up says 0.371.
        ev = _read_json(RESULTS / "final_evaluation.json") or {}
        cfg = (ev.get("configs") or {}).get("F_final" if kind == "fused" else "S_demo") or {}
        ens = cfg.get("ensemble")
        if ens:
            m.update({k: round(float(v), 4) for k, v in ens.items() if k in keys})
            averaged = True
    return {"model": stem, "split": split, "split_name": SPLITS[split]["name"],
            "threshold": meta.get("threshold"), "n_features": meta.get("n_features"),
            "uses_structure": bool(meta.get("use_rsa")), "metrics": m,
            "averaged_over_seeds": averaged}


# ---------------------------------------------------------------- API
@app.get("/api/health")
def health():
    return {"ok": True, "models": sorted(p.stem for p in MODELS.glob("*.json") if not p.stem.endswith("_meta"))}


@app.get("/api/overview")
def overview():
    df = proteins()
    counts = df.dataset.value_counts().to_dict()
    merged = _read_json(RESULTS / "ppi_all_datasets_summary.json")
    rows = []
    for split in SPLITS:
        for kind in ("fused", "sequence"):
            r = metrics_for(split, kind)
            if r.get("metrics"):
                rows.append({**r, "kind": kind})
    return {
        "app": {"name": "Samyoga", "tagline": "Find where a protein binds, from its sequence alone"},
        "benchmark": {
            "proteins": int(len(df)),
            "residues": int(df.length.sum()),
            "binding_residues": int(df.n_pos.sum()),
            "positive_rate": round(float(df.n_pos.sum() / df.length.sum()), 4),
            "train_proteins": int((df.split == "train").sum()),
            "test_proteins": int((df.split == "test").sum()),
            "datasets": counts,
            "source": "DeepPPISP benchmark (Dset_186, PDBset_164, Dset_72)",
        },
        "merged_corpus": None if not merged else {
            "entries": merged.get("entries"), "unique_sequences": merged.get("unique_sequences"),
            "residues": merged.get("unique_residues"), "binding_residues": merged.get("binding_residues_unique"),
            "sources": ["DeepPPISP", "ISPRED-seq", "SPPIDER-seq", "GraphPPIS"],
        },
        "models": rows,
        "paper": PAPER,
        "splits": list(SPLITS.values()),
        "pipeline": [
            {"step": "Sequence", "detail": "A FASTA chain, or one of the benchmark proteins"},
            {"step": "ESM-2", "detail": "A protein language model reads the chain and describes every residue"},
            {"step": "Features", "detail": "Those 640 numbers, plus accessibility and evolutionary profile"},
            {"step": "XGBoost", "detail": "Scores each residue for how likely it is to sit on an interface"},
            {"step": "Explanation", "detail": "SHAP shows which features pushed each score up or down"},
        ],
    }


@app.get("/api/benchmarks")
def benchmarks(q: str = "", limit: int = 100, split: str | None = None):
    df = proteins()
    if split in ("train", "test"):
        df = df[df.split == split]
    if q:
        df = df[df.protein_id.str.contains(q, case=False, na=False) | df.dataset.str.contains(q, case=False, na=False)]
    out = df.head(limit)[["protein_id", "dataset", "split", "length", "n_pos", "pos_rate"]]
    return {"total": int(len(df)), "items": out.to_dict("records")}


@app.get("/api/history")
def history(limit: int = 10):
    items = _read_json(HISTORY, []) or []
    return {"total": len(items), "items": items[:limit]}


@app.delete("/api/history")
def clear_history():
    HISTORY.write_text("[]", encoding="utf-8")
    return {"ok": True}


class PredictIn(BaseModel):
    sequence: str = Field(..., description="FASTA text or a bare amino-acid sequence")
    name: str | None = None
    threshold: float | None = Field(None, ge=0.01, le=0.99)
    split: Literal["protein", "paper"] = "protein"
    save: bool = True


@app.post("/api/predict")
def predict(body: PredictIn):
    from inference import parse_fasta, validate_sequence, features_S, embed

    records = parse_fasta(body.sequence)
    if not records:
        raise HTTPException(400, "no sequence found")
    name, seq = records[0]
    problems = validate_sequence(seq)
    if problems:
        raise HTTPException(400, "; ".join(problems))

    stem = SPLITS[body.split]["models"]["sequence"]
    meta = model_meta(stem) or {}
    model = _xgb(stem)
    thr = float(body.threshold if body.threshold is not None else meta.get("threshold", 0.23))

    t0 = time.time()
    tok, esm = _esm()
    X = features_S(seq, embed(seq, tok, esm), tuple(meta.get("context_halves", ())))
    probs = model.predict_proba(X)[:, 1]
    took = round(time.time() - t0, 2)

    hits = [{"position": int(i), "aa": seq[i], "probability": round(float(p), 4)}
            for i, p in enumerate(probs) if p >= thr]
    top = sorted(hits, key=lambda h: -h["probability"])[:10]
    out = {
        "name": body.name or name, "length": len(seq), "sequence": seq,
        "probabilities": [round(float(p), 4) for p in probs],
        "threshold": thr, "n_predicted": len(hits), "top_sites": top,
        "max_probability": round(float(probs.max()), 4),
        "mean_probability": round(float(probs.mean()), 4),
        "seconds": took,
        "model": stem, "split": body.split, "split_name": SPLITS[body.split]["name"],
        "uses_structure": False,
        "model_note": "Sequence-only model: a pasted chain has no structure, so accessibility "
                      "features cannot be computed for it.",
        "created": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }
    if body.save:
        items = _read_json(HISTORY, []) or []
        items.insert(0, {k: out[k] for k in
                         ("name", "length", "threshold", "n_predicted", "max_probability",
                          "mean_probability", "model", "split", "created", "sequence", "probabilities")})
        HISTORY.parent.mkdir(exist_ok=True)
        HISTORY.write_text(json.dumps(items[:MAX_HISTORY]), encoding="utf-8")
    return out


@app.get("/api/showcase")
def showcase(protein: str | None = None):
    """One already-scored benchmark protein, for the landing animation.

    These are stored predictions from the held-out test set, not a fresh run, so the page
    paints instantly. Both the model's probability and the experimental label are returned,
    so the hero can show where it agreed and where it did not.
    """
    path = RESULTS / "demo_test_probabilities.parquet"
    if not path.exists():
        raise HTTPException(404, "results/demo_test_probabilities.parquet not found")
    df = pd.read_parquet(path)
    meta0 = model_meta("demo_model_S") or {}
    thr0 = float(meta0.get("threshold", 0.23))
    if protein is None:
        # The MEDIAN-performing protein of a readable length, not the best one: a landing
        # animation showing the model's luckiest case would misrepresent it.
        from sklearn.metrics import matthews_corrcoef
        rows = []
        for pid, g in df.groupby("protein_id"):
            if not 90 <= len(g) <= 190 or g.label.nunique() < 2:
                continue
            pred = (g.prob >= thr0).astype(int)
            rows.append((float(matthews_corrcoef(g.label, pred)) if pred.nunique() > 1 else 0.0, pid))
        rows.sort()
        protein = str(rows[len(rows) // 2][1] if rows else df.protein_id.iloc[0])
    g = df[df.protein_id == protein].sort_values("position")
    if g.empty:
        raise HTTPException(404, f"{protein} is not in the held-out test set")
    meta = model_meta("demo_model_S") or {}
    thr = float(meta.get("threshold", 0.23))
    return {
        "protein_id": protein, "length": int(len(g)), "threshold": thr,
        "sequence": "".join(g.aa), "probabilities": [round(float(v), 4) for v in g.prob],
        "labels": [int(v) for v in g.label],
        "n_binding": int(g.label.sum()), "n_predicted": int((g.prob >= thr).sum()),
        "note": "Stored predictions for a held-out test protein (never seen in training).",
    }


@app.get("/api/benchmark/{protein_id}")
def benchmark_protein(protein_id: str):
    """Stored per-residue predictions and experimental labels for one benchmark protein."""
    path = RESULTS / "demo_test_probabilities.parquet"
    if not path.exists():
        raise HTTPException(404, "results/demo_test_probabilities.parquet not found")
    df = pd.read_parquet(path)
    g = df[df.protein_id == protein_id].sort_values("position")
    if g.empty:
        raise HTTPException(404, f"{protein_id} has no stored predictions — it is not one of the "
                                 f"70 held-out test proteins")
    meta = model_meta("demo_model_S") or {}
    thr = float(meta.get("threshold", 0.23))
    probs = g.prob.to_numpy()
    labels = g.label.to_numpy()
    pred = probs >= thr
    tp = int((pred & (labels == 1)).sum())
    return {
        "protein_id": protein_id, "length": int(len(g)), "sequence": "".join(g.aa),
        "probabilities": [round(float(v), 4) for v in probs], "labels": [int(v) for v in labels],
        "threshold": thr, "n_binding": int(labels.sum()), "n_predicted": int(pred.sum()),
        "n_correct": tp,
        "stored": True,
        "note": "Stored predictions from the held-out evaluation, not a fresh run.",
    }


def _curve(y: np.ndarray, p: np.ndarray, kind: str, points: int = 120) -> list[dict]:
    from sklearn.metrics import precision_recall_curve, roc_curve
    if kind == "roc":
        x, yv, _ = roc_curve(y, p)
        key = ("fpr", "tpr")
    else:
        yv, x, _ = precision_recall_curve(y, p)
        key = ("recall", "precision")
    idx = np.unique(np.linspace(0, len(x) - 1, min(points, len(x))).astype(int))
    return [{key[0]: round(float(x[i]), 4), key[1]: round(float(yv[i]), 4)} for i in idx]


@app.get("/api/performance")
def performance(split: Literal["protein", "paper"] = "protein", threshold: float | None = None):
    """Everything the performance page draws, from the stored test predictions."""
    from sklearn.metrics import average_precision_score, matthews_corrcoef, roc_auc_score

    if split == "protein":
        path, col = RESULTS / "test_predictions.parquet", "prob_F_final"
    else:
        path, col = RESULTS / "paper_split_test_predictions.parquet", "prob_F_paper"
    if not path.exists():
        raise HTTPException(404, f"{path.name} not found — run the matching script in src/")
    df = pd.read_parquet(path)
    if col not in df:
        raise HTTPException(500, f"{path.name} has no column {col}")
    y, p = df.label.to_numpy(), df[col].to_numpy()

    stem = SPLITS[split]["models"]["fused"]
    meta = model_meta(stem) or {}
    thr = float(threshold if threshold is not None else meta.get("threshold", 0.5))
    pred = (p >= thr).astype(int)
    tp = int(((pred == 1) & (y == 1)).sum()); fp = int(((pred == 1) & (y == 0)).sum())
    fn = int(((pred == 0) & (y == 1)).sum()); tn = int(((pred == 0) & (y == 0)).sum())
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0

    sweep = []
    for t in np.round(np.arange(0.03, 0.81, 0.02), 2):
        q = (p >= t).astype(int)
        qp = int(((q == 1) & (y == 1)).sum())
        pr = qp / max(int((q == 1).sum()), 1)
        rc = qp / max(int((y == 1).sum()), 1)
        sweep.append({"threshold": float(t), "precision": round(pr, 4), "recall": round(rc, 4),
                      "mcc": round(float(matthews_corrcoef(y, q)) if q.any() else 0.0, 4)})

    return {
        "split": split, "split_info": SPLITS[split], "model": stem,
        "n_residues": int(len(y)), "positive_rate": round(float(y.mean()), 4),
        "threshold": thr, "model_threshold": meta.get("threshold"),
        "headline": metrics_for(split, "fused"),
        "sequence_model": metrics_for(split, "sequence"),
        "paper": PAPER,
        "confusion": {"tp": tp, "fp": fp, "fn": fn, "tn": tn,
                      "precision": round(prec, 4), "recall": round(rec, 4),
                      "accuracy": round((tp + tn) / len(y), 4),
                      "mcc": round(float(matthews_corrcoef(y, pred)) if pred.any() else 0.0, 4)},
        "roc": _curve(y, p, "roc"), "pr": _curve(y, p, "pr"),
        "roc_auc": round(float(roc_auc_score(y, p)), 4),
        "pr_auc": round(float(average_precision_score(y, p)), 4),
        "threshold_sweep": sweep,
        "all_negative": {"accuracy": round(float(1 - y.mean()), 4), "mcc": 0.0,
                         "note": "Predicting 'not binding' for every residue. Any honest accuracy "
                                 "claim has to beat this."},
    }


@lru_cache(maxsize=1)
def _structures() -> dict:
    import gzip
    path = RESULTS / "demo_structures.json.gz"
    if not path.exists():
        return {}
    with gzip.open(path, "rt", encoding="utf-8") as f:
        return json.load(f)


@app.get("/api/structures")
def structures():
    return {"available": sorted(_structures().keys()),
            "note": "Crystal structures exist only for the 70 benchmark test proteins. A pasted "
                    "sequence has no structure, so it cannot be shown in 3D."}


@app.get("/api/structure/{protein_id}")
def structure(protein_id: str):
    s = _structures().get(protein_id)
    if not s:
        raise HTTPException(404, f"no structure stored for {protein_id}")
    scores = benchmark_protein(protein_id)
    return {"protein_id": protein_id, "pdb": s.get("pdb"), "pdb_id": s.get("pdb_id"),
            "chains": s.get("chains"), "mapped": s.get("mapped"), "length": s.get("length"),
            "probabilities": scores["probabilities"], "labels": scores["labels"],
            "threshold": scores["threshold"], "sequence": scores["sequence"]}


@app.get("/api/explain/global")
def explain_global():
    demo = _read_json(RESULTS / "demo_family_importance.json")
    full = _read_json(RESULTS / "shap_family_importance.json")
    if not demo and not full:
        raise HTTPException(404, "no SHAP summary in results/ — run src/explain_shap.py")
    out = {"sequence_model": None, "fused_model": None}
    if demo:
        out["sequence_model"] = {
            "families": demo["families"],
            "share": [round(float(v), 4) for v in demo["share"]],
            "mean_abs_contribution": [round(float(v), 4) for v in demo["mean_abs_contribution"]],
            "base_value_logodds": demo.get("base_value_logodds"),
            "n_residues": demo.get("n_residues"),
        }
    if full:
        share = full.get("family_share_of_total_abs_shap", {})
        out["fused_model"] = {
            "families": list(share.keys()),
            "share": [round(float(v), 4) for v in share.values()],
            "n_explained": full.get("n_explained"),
            "top_features": full.get("top_non_esm_features"),
            "additivity_max_error": full.get("additivity_max_error"),
        }
    out["note"] = ("Shares are of total absolute SHAP contribution. The sequence-only model is the "
                   "one the app runs on a pasted chain; the fused model also sees structure.")
    return out


class ExplainIn(BaseModel):
    sequence: str
    threshold: float | None = None
    split: Literal["protein", "paper"] = "protein"


@app.post("/api/explain/residues")
def explain_residues(body: ExplainIn):
    """Exact per-residue SHAP for a pasted sequence, grouped into feature families.

    Uses XGBoost's own tree SHAP, so the contributions add up to the model's output exactly
    (no sampling, no approximation).
    """
    from inference import parse_fasta, validate_sequence, features_S, embed, family_contributions, families

    records = parse_fasta(body.sequence)
    if not records:
        raise HTTPException(400, "no sequence found")
    name, seq = records[0]
    problems = validate_sequence(seq)
    if problems:
        raise HTTPException(400, "; ".join(problems))

    stem = SPLITS[body.split]["models"]["sequence"]
    meta = model_meta(stem) or {}
    model = _xgb(stem)
    tok, esm = _esm()
    X = features_S(seq, embed(seq, tok, esm), tuple(meta.get("context_halves", ())))
    contrib, bias = family_contributions(model, X, meta)
    probs = model.predict_proba(X)[:, 1]
    thr = float(body.threshold if body.threshold is not None else meta.get("threshold", 0.23))
    return {
        "name": name, "length": len(seq), "sequence": seq, "threshold": thr,
        "families": families(meta), "bias_logodds": round(float(bias), 4),
        "contributions": [[round(float(v), 4) for v in row] for row in contrib],
        "probabilities": [round(float(v), 4) for v in probs],
        "note": "Exact tree SHAP in log-odds: probability = sigmoid(bias + sum of the families).",
    }


# ---------------------------------------------------------------- static app
if DIST.exists():
    app.mount("/assets", StaticFiles(directory=DIST / "assets"), name="assets")

    @app.get("/{path:path}")
    def spa(path: str):
        candidate = DIST / path
        if path and candidate.is_file():
            return FileResponse(candidate)
        return FileResponse(DIST / "index.html")


if __name__ == "__main__":
    import uvicorn
    if not DIST.exists():
        print("web/dist not found - run `npm run build` in web/ first (the API still works).")
    print("Samyoga running at http://127.0.0.1:8000")
    uvicorn.run(app, host="127.0.0.1", port=8000, log_level="warning")
