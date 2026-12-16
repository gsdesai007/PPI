# Samyoga — React frontend

All seven pages, in your order. Streamlit is untouched and still runs; nothing was removed.

## Running it

One command, as before:

```
pip install -r requirements.txt     # adds fastapi and uvicorn
python api/serve.py                 # http://127.0.0.1:8000
```

`api/serve.py` serves the built React app from `web/dist` **and** the JSON API, so the demo needs
Python only. Node is for editing the frontend:

```
cd web
npm install        # first time
npm run dev        # http://localhost:5173, live reload, proxies /api to port 8000
npm run build      # rebuilds web/dist, which serve.py hosts
```

## The pages

1. **Home** — headline, a sequence box you can use straight away, and a live visual of a real
   held-out protein. It uses the **median**-performing chain of a readable length, deliberately
   not the best, so the landing animation does not flatter the model.
2. **Predict** — sequence editor with live validation (non-amino-acid letters flagged as you
   type, length checks), a searchable benchmark picker, and a cut-off slider that explains what
   it does. While it runs you see which stage it is on.
3. **Results** — the chain as a grid of residue tiles, fill by score and a rust underline where
   experiments confirmed binding. Click any tile for its score, its rank and the experimental
   answer. Strongest sites, CSV and JSON export, and a link straight into 3D.
4. **3D view** — the crystal structure in 3Dmol, coloured by prediction, by experiment, or by
   agreement (teal = predicted and confirmed, orange = predicted but not, rust = missed).
   Cartoon or surface. Only the 70 benchmark test proteins have structures; the page says so.
5. **Performance** — ROC, precision–recall, a confusion matrix with a live cut-off slider, and
   the precision/recall/MCC curves. A toggle switches between the protein-level split and the
   paper's split, and the description changes with it. A comparison table puts Kulkarni et al.,
   both of your models, and the "nothing binds" baseline side by side.
6. **Explainability** — SHAP family shares for both models, then exact per-residue contributions
   for a scored sequence. Values add to the model output exactly (XGBoost tree SHAP, no
   sampling): bias + the family bars = the score, verified.
7. **History** — searchable table of saved runs, open any of them, tick two to compare side by
   side. It warns when two runs used different cut-offs, because their site counts are then not
   comparable.

## Design

Your PPI-Bench palette is the Tailwind theme (`web/tailwind.config.js`). Archivo for headings,
Reddit Sans for body, Source Code Pro for sequences. Dark mode is a class on `<html>`, set before
first paint so there is no flash, and remembered in `localStorage`.

No sidebar: a 16px icon rail that expands on hover, and a top bar with the theme toggle and
"New prediction". Cards fade in; everything respects `prefers-reduced-motion`.

## The API

| route | what it returns |
|---|---|
| `GET /api/overview` | benchmark size, every model's metrics **with its split**, the paper's numbers, the pipeline |
| `GET /api/benchmarks?q=&split=&limit=` | the 422 benchmark chains |
| `GET /api/benchmark/{id}` | stored predictions + experimental labels for one test protein |
| `GET /api/showcase` | the hero protein |
| `GET /api/performance?split=&threshold=` | ROC, PR, confusion, threshold sweep, comparison figures |
| `GET /api/structures`, `GET /api/structure/{id}` | which proteins have structures, and the PDB text |
| `POST /api/predict` | scores a pasted sequence with the sequence-only model |
| `POST /api/explain/residues` | exact per-residue SHAP for a pasted sequence |
| `GET /api/explain/global` | SHAP family shares |
| `GET/DELETE /api/history` | the last 50 predictions (`results/prediction_history.json`) |

Every response carrying a metric also carries which split produced it, so the interface cannot
show a random-residue figure next to a protein-level one without saying which is which. The
protein-level numbers come from `results/final_evaluation.json` (the 3-seed ensemble, MCC 0.371),
not from the model metadata, which stores seed 0 alone.

First `/api/predict` or `/api/explain/residues` call takes about 45 seconds — that is ESM-2
loading. Later calls are quick.

## Checked

Every page rendered in both themes with no console errors, and the full path was walked in a real
browser: Predict → pick 1f60_B → Results (90 residue tiles, click one) → 3D (structure renders).
Screenshots of all seven pages in both themes are in the project files under `samyoga/react/shots/`.

Do not commit `web/node_modules`.
