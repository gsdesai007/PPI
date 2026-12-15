"""BindSpot: predict protein-protein interface residues from a sequence.   Run:  python -m streamlit run app/streamlit_app.py

A guided page: set up a run (benchmark protein or your own sequence, operating point)  ->  see the result (the answer first)
->  why (per-residue explanation).  Method and Benchmarks are reference tabs on the same page.
Sequence-only demo model (ESM-2 embeddings [+ neighbourhood means] + amino-acid composition + chain length + relative position, XGBoost);
the language-model size and context windows are read from models/demo_model_S_meta.json.
Held-out test performance of this saved model (70 proteins, models/demo_model_S_meta.json): MCC 0.26, PR-AUC 0.40
-> a research prototype, not a validated predictor. The research model reaches MCC 0.37 only by adding RSA, which needs a
3D structure, so this sequence-only demo cannot use it.

Design: the "PPI-Bench" Material 3 palette (primary teal #005C55, tertiary rust, surfaces #F7FAF8) with Archivo headlines,
Reddit Sans body text and Source Code Pro residues. Teal = what the model says, rust = what experiments say, in every view.
The two data colours (teal #0D9488, rust #9C573A) pass the dataviz checks (lightness band, chroma, colour-vision separation,
>= 3:1 contrast) on both the light and the dark chart surface. The dark theme is derived from the same tonal palettes.
"""
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.metrics import average_precision_score

from inference import (MAX_LEN, families, family_contributions, features_S, load_demo_model, load_esm, parse_fasta,
                       validate_sequence)

st.set_page_config(page_title="BindSpot", page_icon=None, layout="wide")

# ----------------------------------------------------------------------------------------------------------- design tokens
# PPI-Bench palette (Material 3). Light values come from the palette; dark values are the matching Material 3 dark-scheme tones
# of the same tonal palettes (primary 80 = the palette's inverse-primary #80D5CB, neutral 6/10/17, neutral-variant 30/60/80).
# Every text token is >= 4.5:1 on its surface (muted text is neutral-variant 43, one step darker than outline #6E7977, which only
# reaches 4.5:1 on pure white). Data colours (model, truth) are identical in both modes and validated on both chart surfaces:
# teal #0D9488 (one step lighter than the palette's #0F766E, whose chroma is too low to read as a hue in charts) and rust #9C573A
# (the palette's tertiary-container). Warning amber, success green and error red stay reserved for status.
LIGHT = dict(page="#f7faf8", surface="#ffffff", soft="#dcefeb", ink="#191c1b", ink2="#3f4947", muted="#5f6a68", grid="#e5e9e7",
             axis="#bdc9c6", border="#d2dcda", brand="#005c55", on_brand="#ffffff", accent="#15803d",
             model="#0d9488", model_hi="#005c55", truth="#9c573a", zero="#6e7977",
             ramp=("#dcefeb", "#005c55"), note_bg="#ffede5", note_ink="#763300", focus="#005c55")
DARK = dict(page="#101413", surface="#191c1b", soft="#173532", ink="#e0e3e1", ink2="#bec9c6", muted="#899391", grid="#272b2a",
            axis="#3f4947", border="#3f4947", brand="#80d5cb", on_brand="#003733", accent="#79db8d",
            model="#0d9488", model_hi="#80d5cb", truth="#9c573a", zero="#899391",
            ramp=("#173532", "#80d5cb"), note_bg="#33261e", note_ink="#ffb68e", focus="#80d5cb")
try:
    MODE = st.context.theme.type or "light"
except Exception:
    MODE = "light"
T = DARK if MODE == "dark" else LIGHT
PMAX = 0.6                     # probability that maps to the strongest tile colour (fixed, so proteins are comparable)
# CSS colours resolve in the browser with light-dark(), keyed to .stApp's live color-scheme, so the page follows a theme switch
# instantly (Streamlit does not rerun the script on a theme change; the hook further down reruns once for the charts).
V = {k: f"var(--is-{k.replace('_', '-')})" for k, v in LIGHT.items() if isinstance(v, str)}
CSS_VARS = " ".join(f"--is-{k.replace('_', '-')}: light-dark({LIGHT[k]}, {DARK[k]});" for k in V)
STEPS = ["1  Choose a protein", "2  See the result", "3  Why?"]
NAV = ["Predict", "Method", "Benchmarks"]
DSETS = ["Dset_72", "Dset_186", "PDBset_164"]


def mix(c1: str, c2: str, t: float) -> str:
    a = [int(c1[i:i + 2], 16) for i in (1, 3, 5)]
    b = [int(c2[i:i + 2], 16) for i in (1, 3, 5)]
    return "#" + "".join(f"{int(round(x + (y - x) * min(max(t, 0), 1))):02x}" for x, y in zip(a, b))


def ramp(p: float) -> str:
    return mix(T["ramp"][0], T["ramp"][1], p / PMAX)


def _lum(c: str) -> float:
    ch = [int(c[i:i + 2], 16) / 255 for i in (1, 3, 5)]
    r, g, b = (v / 12.92 if v <= 0.04045 else ((v + 0.055) / 1.055) ** 2.4 for v in ch)
    return 0.2126 * r + 0.7152 * g + 0.0722 * b


def ink_on(bg: str) -> str:
    """Black or white text, whichever has the higher WCAG contrast on this tile colour. Black and white (not a tinted ink) keep
    every tile >= 4.58:1, even mid-ramp, where any tinted dark ink would drop below 4.5:1."""
    y = _lum(bg)
    return "#000000" if (y + 0.05) / 0.05 >= 1.05 / (y + 0.05) else "#ffffff"


st.markdown(f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Archivo:wght@600;700&family=Reddit+Sans:wght@400;500;600;700&family=Source+Code+Pro:wght@500;600;700&display=swap');
.stApp {{ {CSS_VARS} }}
html, body, [class*="st-"], .stApp {{ font-family: "Reddit Sans", system-ui, "Segoe UI", sans-serif; }}
[data-testid="stIconMaterial"], [data-testid="stIconMaterial"] * {{ font-family: "Material Symbols Rounded" !important; }}
.stApp h1, .stApp h2, .stApp h3, .is-big, .is-brand b, .is-empty b {{ font-family: "Archivo", "Reddit Sans", system-ui, sans-serif; font-weight:700; letter-spacing:-0.01em; }}
code, pre, .is-t {{ font-family: "Source Code Pro", ui-monospace, "Cascadia Mono", Consolas, monospace; }}
.block-container {{ padding-top: 4rem; max-width: 1100px; }}   /* clears Streamlit's floating toolbar (Deploy / menu), which overlaps anything higher */

/* header */
.is-top {{ display:flex; align-items:center; justify-content:space-between; gap:16px; flex-wrap:wrap; margin-bottom:6px; }}
.is-brand {{ display:flex; align-items:center; gap:14px; }}
.is-brand b {{ display:block; font-size:1.75rem; font-weight:700; letter-spacing:-0.02em; color:{V['ink']}; line-height:1.25; }}
.is-brand span {{ color:{V['ink2']}; font-size:0.98rem; }}
.is-pill {{ display:inline-block; border:1px solid {V['border']}; background:{V['surface']}; color:{V['ink2']}; border-radius:999px;
  padding:5px 12px; font-size:0.8rem; font-weight:600; }}

/* stepper: the "step" segmented control (inside st.container(key="stepper")) restyled as three big, equal steps */
.st-key-stepper [data-testid="stElementContainer"], .st-key-stepper [data-testid="stButtonGroup"],
.st-key-stepper [data-testid="stButtonGroup"] > div {{ width:100% !important; }}
.st-key-stepper [data-testid="stButtonGroup"] > div {{ display:grid !important; grid-template-columns:repeat(3, 1fr); gap:10px; }}
.st-key-stepper button, .st-key-stepper button p {{ font-weight:600; }}
.st-key-stepper button {{ min-height:52px; width:100%; border-radius:12px !important; font-family:"Reddit Sans", system-ui, sans-serif; font-weight:600;
  font-size:0.98rem; border:1.5px solid {V['border']} !important; background:{V['surface']}; color:{V['ink2']}; }}
.st-key-stepper button[kind*="Active"], .st-key-stepper button[aria-checked="true"], .st-key-stepper button[data-selected="true"] {{ background:{V['brand']} !important; color:{V['on_brand']} !important; border-color:{V['brand']} !important;
  box-shadow:0 8px 20px -10px {V['brand']}; }}

/* cards */
.is-card {{ background:{V['surface']}; border:1px solid {V['border']}; border-radius:16px; padding:20px 22px; }}
.is-result {{ display:flex; gap:22px; align-items:center; flex-wrap:wrap; background:linear-gradient(135deg, {V['soft']}, {V['surface']} 70%);
  border:1px solid {V['border']}; border-radius:18px; padding:20px 24px; margin:4px 0 12px 0; }}
.is-big {{ font-size:3.1rem; font-weight:700; color:{V['brand']}; line-height:1; }}
.is-result .t {{ font-size:1.15rem; font-weight:600; color:{V['ink']}; }}
.is-result .s {{ color:{V['ink2']}; font-size:0.92rem; margin-top:4px; }}
.is-chip {{ display:inline-flex; align-items:center; gap:6px; background:{V['surface']}; border:1px solid {V['border']}; border-radius:999px;
  padding:4px 11px; font-size:0.84rem; color:{V['ink']}; margin:6px 6px 0 0; }}
.is-chip i {{ width:9px; height:9px; border-radius:50%; display:inline-block; }}
.is-note {{ background:{V['note_bg']}; color:{V['note_ink']}; border-radius:10px; padding:8px 12px; font-size:0.85rem; margin:8px 0 2px 0; }}
.is-empty {{ text-align:center; padding:34px 20px; }}
.is-empty b {{ font-size:1.2rem; color:{V['ink']}; display:block; margin-bottom:6px; }}
.is-empty span {{ color:{V['ink2']}; }}

/* residue tiles: the main answer */
.is-legend {{ display:flex; flex-wrap:wrap; gap:6px 18px; font-size:0.84rem; color:{V['ink2']}; margin:2px 0 10px 0; align-items:center; }}
.is-legend i {{ display:inline-block; vertical-align:middle; margin-right:6px; border-radius:4px; }}
.is-tiles {{ display:flex; flex-wrap:wrap; gap:12px 14px; padding-bottom:18px; }}
.is-chunk small {{ display:block; color:{V['muted']}; font-size:0.7rem; margin:0 0 2px 2px; font-variant-numeric:tabular-nums; }}
.is-chunk div {{ display:flex; gap:3px; }}
.is-t {{ width:22px; height:28px; display:inline-flex; align-items:center; justify-content:center; border-radius:5px;
  font-size:13px; font-weight:500; border-bottom:4px solid transparent; }}
/* flagged: an ink ring separated from the tile by a surface-coloured ring, so it shows on pale AND deep tiles in both themes */
.is-t.f {{ font-weight:700; box-shadow:inset 0 0 0 1.5px {V['surface']}, 0 0 0 2px {V['ink']}; }}
.is-t.k {{ border-bottom-color:{V['truth']}; }}
.is-t.s {{ transform:translateY(-4px) scale(1.12); position:relative; z-index:1; }}   /* the residue being explained */

/* controls: friendly targets, visible focus, gentle motion */
button, [role="tab"], [data-baseweb="select"], [role="radio"], label {{ cursor:pointer; }}
.stButton > button, .stDownloadButton > button {{ min-height:44px; border-radius:10px; font-weight:600; transition:transform 120ms ease, box-shadow 150ms ease; }}
.stButton > button[kind="primary"] {{ background:{V['brand']}; border-color:{V['brand']}; color:{V['on_brand']}; }}
.stButton > button[kind="primary"]:hover {{ transform:translateY(-1px); box-shadow:0 8px 20px -10px {V['brand']}; }}
button:focus-visible, [role="tab"]:focus-visible, [role="radio"]:focus-visible, textarea:focus-visible {{ outline:3px solid {V['focus']} !important; outline-offset:2px; }}
@media (prefers-reduced-motion: reduce) {{ *, *::before, *::after {{ transition:none !important; animation:none !important; }} }}
.st-key-theme_hook {{ position:absolute; width:1px; height:1px; overflow:hidden; opacity:0; pointer-events:none; }}
.is-result > div:last-child {{ flex:1 1 320px; min-width:0; }}

/* ===================================================================================== PPI-Bench layout (landing page) */
/* top bar */
.st-key-topbar {{ border-bottom:1px solid {V['border']}; padding:0 0 10px 0; margin-bottom:28px; }}
.is-logo {{ display:flex; align-items:center; gap:12px; }}
.is-logo .m {{ width:46px; height:46px; border-radius:13px; background:{V['brand']}; display:flex; align-items:center;
  justify-content:center; flex:0 0 auto; box-shadow:0 1px 2px rgba(0,0,0,0.12); }}
.is-logo b {{ font-family:"Archivo", system-ui, sans-serif; font-weight:700; font-size:1.38rem; letter-spacing:-0.025em;
  color:{V['ink']}; white-space:nowrap; }}
.is-logo b i {{ font-style:normal; color:{V['brand']}; }}
.st-key-navpick [data-testid="stButtonGroup"] > div {{ gap:2px; flex-wrap:nowrap !important; }}
.st-key-navpick button {{ background:transparent !important; border:none !important; border-bottom:2.5px solid transparent !important;
  border-radius:0 !important; min-height:42px; padding:0 15px !important; color:{V['ink2']} !important; box-shadow:none !important; }}
.st-key-navpick button p {{ font-weight:500; }}
.st-key-navpick button[kind*="Active"], .st-key-navpick button[aria-checked="true"], .st-key-navpick button[data-selected="true"] {{
  border-bottom-color:{V['brand']} !important; color:{V['brand']} !important; }}
.st-key-navpick button[kind*="Active"] p, .st-key-navpick button[aria-checked="true"] p, .st-key-navpick button[data-selected="true"] p {{ font-weight:700; }}
.is-right {{ display:flex; align-items:center; justify-content:flex-end; gap:16px; }}
.is-cite {{ color:{V['ink2']}; font-size:0.86rem; white-space:nowrap; }}
.is-vpill {{ border:1px solid {V['border']}; border-radius:999px; padding:6px 13px; font-family:"Source Code Pro", monospace;
  font-size:0.74rem; font-weight:600; color:{V['ink2']}; letter-spacing:0.06em; white-space:nowrap; }}

/* page header */
.is-eyebrow {{ font-family:"Source Code Pro", monospace; font-size:0.76rem; font-weight:600; letter-spacing:0.17em;
  color:{V['brand']}; text-transform:uppercase; margin-bottom:12px; }}
.is-h1 {{ font-family:"Archivo", system-ui, sans-serif; font-weight:700; font-size:2.3rem; line-height:1.1;
  letter-spacing:-0.03em; color:{V['ink']}; margin:0 0 12px 0; }}
.is-lede {{ color:{V['ink2']}; font-size:1.02rem; max-width:62ch; margin-bottom:4px; }}
.is-status {{ display:flex; align-items:center; justify-content:flex-end; gap:9px; color:{V['ink2']}; font-size:0.87rem;
  padding-bottom:4px; }}
.st-key-pagehead {{ margin-bottom:28px; }}
.is-status i {{ width:9px; height:9px; border-radius:50%; background:{V['accent']}; flex:0 0 auto; }}

/* cards */
.st-key-dsetcard, .st-key-seqcard, .st-key-setcard, .st-key-panel {{ background:{V['surface']}; border:1px solid {V['border']};
  border-radius:16px; padding:20px 24px 22px 24px; margin-bottom:20px; }}
.is-sec {{ font-family:"Archivo", system-ui, sans-serif; font-weight:700; font-size:1.08rem; color:{V['ink']}; line-height:1.3; }}
.is-sub {{ color:{V['muted']}; font-size:0.88rem; margin-top:4px; }}
.is-stats {{ font-family:"Source Code Pro", monospace; font-size:0.77rem; color:{V['muted']}; text-align:right; white-space:nowrap; }}
.is-stats b {{ color:{V['ink']}; font-weight:600; }}
/* the rust family, but the readable tone of it: {V['truth']} as text is only 3.1:1 on the dark card surface */
.is-stats em {{ color:{V['note_ink']}; font-style:normal; font-weight:600; }}
.is-lab {{ font-family:"Source Code Pro", monospace; font-size:0.72rem; font-weight:600; letter-spacing:0.13em;
  text-transform:uppercase; color:{V['muted']}; margin:18px 0 9px 0; }}
.is-strip {{ background:{V['page']}; border:1px solid {V['grid']}; border-radius:10px; padding:11px 14px; font-size:0.87rem;
  color:{V['ink2']}; line-height:1.55; }}
.is-strip b {{ color:{V['ink']}; font-weight:600; }}
.is-foot {{ font-family:"Source Code Pro", monospace; font-size:0.81rem; color:{V['muted']}; padding-top:4px; }}
.is-foot em {{ font-style:normal; color:{V['brand']}; }}

/* dataset chips */
.st-key-dsetpick button {{ border-radius:999px !important; min-height:38px; padding:0 17px !important;
  border:1px solid {V['border']} !important; background:{V['surface']} !important; color:{V['ink2']} !important; box-shadow:none !important; }}
.st-key-dsetpick button p {{ font-family:"Source Code Pro", monospace; font-size:0.81rem; font-weight:600; }}
.st-key-dsetpick button[kind*="Active"], .st-key-dsetpick button[aria-checked="true"], .st-key-dsetpick button[data-selected="true"] {{
  background:{V['brand']} !important; color:{V['on_brand']} !important; border-color:{V['brand']} !important; }}

/* operating-point option cards */
.st-key-oppick [data-testid="stElementContainer"], .st-key-oppick [data-testid="stButtonGroup"],
.st-key-oppick [data-testid="stButtonGroup"] > div {{ width:100% !important; }}
.st-key-oppick [data-testid="stButtonGroup"] > div {{ display:grid !important; grid-template-columns:repeat(2, 1fr); gap:14px; }}
.st-key-oppick button {{ width:100%; min-height:78px; border-radius:12px !important; border:1.5px solid {V['border']} !important;
  background:{V['surface']} !important; color:{V['ink']} !important; justify-content:flex-start !important;
  padding:13px 17px !important; box-shadow:none !important; }}
.st-key-oppick button p {{ text-align:left; width:100%; line-height:1.5; font-size:0.92rem; }}
.st-key-oppick button p strong {{ font-weight:700; }}
.st-key-oppick button[kind*="Active"], .st-key-oppick button[aria-checked="true"], .st-key-oppick button[data-selected="true"] {{
  border-color:{V['brand']} !important; background:{V['soft']} !important; box-shadow:inset 0 0 0 1px {V['brand']} !important; }}

/* sequence box, link-style button, run button */
.st-key-seqcard textarea {{ font-family:"Source Code Pro", monospace !important; font-size:0.9rem !important; line-height:1.75;
  letter-spacing:0.045em; background:{V['page']} !important; border-radius:12px !important; }}
.st-key-use_example button {{ background:transparent !important; border:none !important; box-shadow:none !important;
  color:{V['brand']} !important; padding:0 !important; min-height:30px; justify-content:flex-end !important; }}
.st-key-use_example button p {{ font-family:"Source Code Pro", monospace; font-weight:600; font-size:0.82rem; }}
.st-key-use_example button:hover p {{ text-decoration:underline; }}
.st-key-predict button {{ min-height:56px; font-size:1.02rem; margin-top:18px; }}

/* metric rows (settings summary and the Benchmarks page) */
.is-mrow {{ display:grid; grid-template-columns:132px 1fr 56px; align-items:center; gap:14px; margin:10px 0; font-size:0.89rem; }}
.is-mrow span {{ color:{V['ink2']}; }}
.is-mrow b {{ font-family:"Source Code Pro", monospace; font-weight:600; color:{V['ink']}; text-align:right; }}
.is-bar {{ display:block; height:7px; border-radius:4px; background:{V['grid']}; overflow:hidden; }}
.is-bar i {{ display:block; height:100%; border-radius:4px; background:{V['model']}; }}
.is-steps {{ counter-reset:s; }}
.is-steps > div {{ display:grid; grid-template-columns:34px 1fr; gap:14px; padding:13px 0; border-top:1px solid {V['grid']}; }}
.is-steps > div:first-child {{ border-top:none; }}
.is-steps > div::before {{ counter-increment:s; content:counter(s); width:30px; height:30px; border-radius:9px;
  background:{V['soft']}; color:{V['brand']}; font-family:"Source Code Pro", monospace; font-weight:700; font-size:0.84rem;
  display:flex; align-items:center; justify-content:center; }}
.is-steps b {{ display:block; color:{V['ink']}; font-weight:600; margin-bottom:3px; }}
.is-steps span {{ color:{V['ink2']}; font-size:0.9rem; }}
</style>""", unsafe_allow_html=True)

# Theme switch -> rerun once so the Altair charts (coloured in Python) redraw. Uses Streamlit's own "R" rerun key, which keeps the
# current step, protein, threshold and pasted sequence. Does nothing if the parent page is not reachable.
with st.container(key="theme_hook"):
    st.iframe("""<script>
try {
  const doc = window.parent.document, app = () => doc.querySelector('.stApp');
  const scheme = () => app() ? getComputedStyle(app()).colorScheme : '';
  let last = scheme();
  setInterval(() => { const now = scheme();
    if (now && now !== last) { last = now;
      doc.dispatchEvent(new KeyboardEvent('keydown', {key: 'r', code: 'KeyR', keyCode: 82, which: 82, bubbles: true})); } }, 400);
} catch (e) {}
</script>""", height=1)


# ----------------------------------------------------------------------------------------------------------------- data
@st.cache_resource(show_spinner="Loading the ESM-2 protein language model (first sequence only, about 30 s)...")
def get_esm():
    return load_esm(get_model()[1]["esm_size"])


@st.cache_resource(show_spinner=False)
def get_model():
    return load_demo_model()


@st.cache_data(show_spinner=False)
def score_pasted(seq: str) -> dict:
    tok, esm = get_esm()
    from inference import embed
    model, meta = get_model()
    X = features_S(seq, embed(seq, tok, esm), tuple(meta["context_halves"]))
    fam, bias = family_contributions(model, X, meta)
    return {"p": model.predict_proba(X)[:, 1], "fam": fam, "bias": bias}


@st.cache_data(show_spinner=False)
def held_out() -> dict:
    """Held-out TEST proteins (never used for training, early stopping, thresholds or tuning): sequence, labels, probabilities."""
    df = pd.read_parquet(ROOT / "results" / "demo_test_probabilities.parquet")
    return {pid: {"seq": "".join(g["aa"]), "labels": g["label"].to_numpy(), "p": g["prob"].to_numpy(dtype=float)}
            for pid, g in df.groupby("protein_id", sort=True)}


@st.cache_data(show_spinner=False)
def contrib_held_out(pid: str) -> dict:
    ids = pd.read_parquet(ROOT / "data" / "processed" / "residues.parquet", columns=["protein_id"])["protein_id"].to_numpy()
    rows = np.flatnonzero(ids == pid)
    meta = get_model()[1]
    emb = np.load(ROOT / "data" / "processed" / f"esm2_{meta['esm_size']}.npy", mmap_mode="r")[rows].astype(np.float32)
    model, _ = get_model()
    X = features_S(held_out()[pid]["seq"], emb, tuple(meta["context_halves"]))
    fam, bias = family_contributions(model, X, meta)
    return {"fam": fam, "bias": bias}


@st.cache_data(show_spinner=False)
def threshold_curve() -> pd.DataFrame:
    return pd.read_csv(ROOT / "results" / "demo_threshold_curve.csv")


@st.cache_data(show_spinner=False)
def family_importance() -> dict:
    return json.loads((ROOT / "results" / "demo_family_importance.json").read_text(encoding="utf-8"))


_, META = get_model()
DEFAULT_THR = float(META["threshold"])
FAMILIES = families(META)
ESM_DIM, ESM_SIZE, N_CTX = int(META["esm_dim"]), META["esm_size"], len(META["context_halves"])
HELD = held_out()
UBIQUITIN = ">ubiquitin\nMQIFVKTLTGKTITLEVEPSDTIENVKAKIQDKEGIPPDQQRLIFAGKQLEDGRTLSDYNIQKESTLHLVLRLRGG"
SRC_TEST, SRC_OWN = "Test protein (answer known)", "My own sequence"

ss = st.session_state
# Streamlit forgets a widget's value on any run where that widget is not drawn (e.g. the protein picker while on step 2).
# Re-assigning the keys at the top of every run keeps the choices across steps. Widgets therefore get their start values
# here, never through default=/index=/value= (which would clash with values set through session state).
ss.setdefault("step", STEPS[0])
ss.setdefault("source", SRC_TEST)
ss.setdefault("pid", "3e1z_B" if "3e1z_B" in HELD else next(iter(HELD)))
ss.setdefault("seq_text", "")
ss.setdefault("thr", DEFAULT_THR)
for _k in [k for k in ss.keys() if k in ("step", "source", "pid", "seq_text", "thr") or str(k).startswith("why_")]:
    ss[_k] = ss[_k]


# ------------------------------------------------------------------------------- landing page: datasets, operating points
@st.cache_data(show_spinner=False)
def dataset_stats():
    """Real size of each benchmark subset, and which subset every held-out protein belongs to."""
    p = pd.read_csv(ROOT / "data" / "processed" / "proteins.csv")
    g = p.groupby("dset").agg(n=("protein_id", "size"), res=("length", "sum"), pos=("n_pos", "sum"))
    out = {k: {"n": int(v["n"]), "res": int(v["res"]), "pos": int(v["pos"])} for k, v in g.iterrows()}
    out["__all__"] = {"n": int(len(p)), "res": int(p["length"].sum()), "pos": int(p["n_pos"].sum())}
    return out, p.loc[p["split"] == "test"].set_index("protein_id")["dset"].to_dict()


@st.cache_data(show_spinner=False)
def final_eval() -> dict:
    """The research model's held-out numbers (ESM-2 + RSA, 3-seed ensemble). Absent in a stripped checkout."""
    try:
        return json.loads((ROOT / "results" / "final_evaluation.json").read_text(encoding="utf-8"))["configs"]["F_final"]
    except Exception:
        return {}


@st.cache_data(show_spinner=False)
def op_points() -> dict:
    """Two honest operating points of the one demo model, read off its measured threshold curve - not two models."""
    c, out = threshold_curve(), {}
    for name, t in (("Balanced", DEFAULT_THR), ("High recall", 0.15)):
        r = c.iloc[(c["threshold"] - t).abs().argmin()]
        out[name] = {"threshold": round(float(r["threshold"]), 2), "precision": float(r["precision"]),
                     "recall": float(r["recall"]), "mcc": float(r["mcc"]), "share": float(r["share_flagged"])}
    return out


OP = op_points()
OP_NAMES = list(OP)
OP_SUB = {"Balanced": "Fewer flags, surer ones", "High recall": "Catches more real sites"}
OP_OPTS = [f"**{n}**  \n{OP_SUB[n]} · precision {OP[n]['precision']:.2f} · recall {OP[n]['recall']:.2f}" for n in OP_NAMES]
OP_BY_LABEL = dict(zip(OP_OPTS, OP_NAMES))

ss.setdefault("nav", NAV[0])
ss.setdefault("dset", None)
ss.setdefault("op", OP_OPTS[0])
ss.setdefault("loaded", None)
for _k in ("nav", "dset", "op"):
    ss[_k] = ss[_k]


def seq_len(text: str) -> int:
    """Residues in the box, ignoring FASTA headers, spaces and line numbers."""
    return len(re.sub(r"[^A-Za-z]", "", re.sub(r"^\s*>.*$", "", text, flags=re.M)))


def load_pid():
    """Put the chosen held-out protein in the box. Its stored probabilities and real labels are then used as they are."""
    pid = ss.get("pid")
    ss["seq_text"] = f">{pid}\n{HELD[pid]['seq']}"
    ss["loaded"], ss["source"], ss["paste_errors"] = ss["seq_text"], SRC_TEST, []


def load_example():
    ss["seq_text"], ss["loaded"], ss["source"], ss["paste_errors"] = UBIQUITIN, None, SRC_OWN, []


def on_text():
    """Editing a loaded benchmark protein makes it your own sequence, so it gets scored rather than looked up."""
    ss["source"] = SRC_TEST if ss.get("seq_text", "") and ss.get("seq_text") == ss.get("loaded") else SRC_OWN


def keep_op():
    if ss.get("op") is None:
        ss["op"] = ss.get("_last_op", OP_OPTS[0])


def on_run():
    """One run button: an untouched benchmark protein is looked up, anything else is embedded and scored."""
    ss["thr"] = OP[OP_BY_LABEL.get(ss.get("op"), OP_NAMES[0])]["threshold"]
    if ss.get("seq_text", "") and ss.get("seq_text") == ss.get("loaded"):
        ss["source"], ss["paste_errors"] = SRC_TEST, []
        go(1)
        return
    ss["source"] = SRC_OWN
    on_predict()


if ss.setdefault("_preload", True):          # open with a benchmark protein in the box rather than an empty page
    ss["_preload"] = False
    load_pid()


def go(step: int):
    ss["step"] = STEPS[step]


def keep_step():
    """Clicking the active step again would deselect it; stay where we are instead."""
    if ss.get("step") is None:
        ss["step"] = ss.get("_last_step", STEPS[0])
    # Leaving step 1 through the stepper with edited, un-submitted text would show the previous sequence's result.
    if (ss.get("_last_step") == STEPS[0] and ss["step"] != STEPS[0] and ss.get("source") == SRC_OWN
            and ss.get("seq_text", "") != ss.get("pasted_text")):
        target = ss["step"]
        if on_predict():
            ss["step"] = target
        else:
            ss["step"] = STEPS[0]


def unique_names(recs):
    """FASTA headers can repeat or carry characters that break HTML or file names: make them safe and unique."""
    out, seen = [], {}
    for nm, sq in recs:
        nm = re.sub(r"[^A-Za-z0-9_.\-]+", "_", nm).strip("_") or "sequence"
        seen[nm] = seen.get(nm, 0) + 1
        out.append((nm if seen[nm] == 1 else f"{nm}_{seen[nm]}", sq))
    return out


def on_predict() -> bool:
    """Validate pasted text before leaving step 1, so errors are shown right next to the box. True if something can be scored."""
    recs = unique_names(parse_fasta(ss.get("seq_text", "")))
    ss["pasted_text"] = ss.get("seq_text", "")
    ss["pasted_n"] = len(recs)
    ss["pasted"] = recs[:5]
    ss["paste_errors"] = [f"{nm}: " + "; ".join(pr) for nm, sq in recs[:5] if (pr := validate_sequence(sq))]
    if not recs:
        ss["paste_errors"] = ["Paste a sequence first (or press Use example)."]
    ok = bool(recs) and len(ss["paste_errors"]) < len(recs[:5])
    if ok:
        go(1)
    return ok


# ------------------------------------------------------------------------------------------------------------ charts
def style(chart: alt.Chart) -> alt.Chart:
    return (chart.configure(background=T["surface"], font="Reddit Sans, system-ui, Segoe UI, sans-serif")
            .configure_axis(labelColor=T["ink2"], titleColor=T["ink2"], gridColor=T["grid"], domainColor=T["axis"],
                            tickColor=T["axis"], labelFontSize=11, titleFontSize=11, titleFontWeight="normal")
            .configure_view(stroke=None)
            .configure_legend(labelColor=T["ink2"], titleColor=T["ink2"], labelFontSize=11, titleFontSize=11, orient="top"))


def residue_df(seq, p, labels, thr):
    df = pd.DataFrame({"position": np.arange(1, len(seq) + 1), "residue": list(seq), "probability": p})
    df["flagged"] = df["probability"] >= thr
    df["x0"], df["x1"] = df["position"] - 0.5, df["position"] + 0.5
    df["label"] = df["position"].astype(str) + " " + df["residue"]
    df["known"] = (labels == 1) if labels is not None else False
    return df


def profile_chart(df, thr, has_labels, ymax):
    """Probability along the chain + flagged points (+ the known interface lane). Hover shows a residue; drag selects a region."""
    x0, x1 = float(df["position"].min()) - 0.5, float(df["position"].max()) + 0.5
    ylo = -0.11 if has_labels else -0.02
    xscale, yscale = alt.Scale(domain=[x0, x1], nice=False), alt.Scale(domain=[ylo, ymax], nice=False)
    xs = alt.X("position:Q", scale=xscale, axis=alt.Axis(title="Residue position", grid=False, tickMinStep=1))
    ys = alt.Y("probability:Q", scale=yscale, axis=alt.Axis(title="Interface probability", values=[v for v in (0, 0.2, 0.4, 0.6, 0.8) if v <= ymax], format=".1f"))
    tip = [alt.Tooltip("label:N", title="Residue"), alt.Tooltip("probability:Q", title="Probability", format=".2f")]
    if has_labels:
        tip.append(alt.Tooltip("known:N", title="Known interface"))
    hover = alt.selection_point(name="hover", nearest=True, on="mouseover", fields=["position"], empty=False, clear="mouseout")
    brush = alt.selection_interval(name="brush", encodings=["x"], mark=alt.BrushConfig(fill=T["model"], fillOpacity=0.10, stroke=T["model"]))
    base = alt.Chart(df)
    layers = [base.mark_area(color=T["model"], opacity=0.15, clip=True).encode(x=xs, y=ys, y2=alt.datum(0)),
              base.mark_line(color=T["model"], strokeWidth=2, clip=True).encode(x=xs, y=ys),
              alt.Chart(pd.DataFrame({"y": [thr]})).mark_rule(color=T["muted"], strokeDash=[5, 4]).encode(y=alt.Y("y:Q", scale=yscale))]
    if len(df) <= 450:
        layers.append(base.transform_filter(alt.datum.flagged == True).mark_point(                       # noqa: E712
            filled=True, size=58, color=T["model_hi"], stroke=T["surface"], strokeWidth=1.5).encode(x=xs, y=ys))
    if has_labels:
        layers.append(base.transform_filter(alt.datum.known == True).mark_rect(color=T["truth"], clip=True).encode(      # noqa: E712
            x=alt.X("x0:Q", scale=xscale), x2="x1:Q", y=alt.Y("lo:Q", scale=yscale), y2="hi:Q",
            tooltip=[alt.Tooltip("label:N", title="Known interface residue")]).transform_calculate(lo="-0.095", hi="-0.04"))
    layers.append(base.mark_point(opacity=0, size=260).encode(x=xs, y=ys, tooltip=tip).add_params(hover))
    layers.append(base.mark_rule(color=T["muted"]).encode(x=xs, opacity=alt.condition(hover, alt.value(0.7), alt.value(0))))
    layers.append(base.transform_filter(hover).mark_point(filled=True, size=90, color=T["model"], stroke=T["surface"], strokeWidth=2).encode(x=xs, y=ys))
    return style(alt.layer(*layers).add_params(brush).properties(height=250))


def tiles_html(seq, p, thr, known=None, start=1, sel=None):
    """The sequence as coloured tiles in groups of ten: darker = more likely interface, outlined = flagged, orange underline = known."""
    out, chunk = [], []
    for i, (a, v) in enumerate(zip(seq, p)):
        bg = ramp(v)
        cls = "is-t" + (" f" if v >= thr else "") + (" k" if (known is not None and known[i]) else "") + (" s" if sel == start + i else "")
        chunk.append(f'<span class="{cls}" title="{start + i} {a}: probability {v:.2f}" style="background:{bg};color:{ink_on(bg)}">{a}</span>')
        if len(chunk) == 10 or i == len(seq) - 1:
            out.append(f'<div class="is-chunk"><small>{start + i - len(chunk) + 1}</small><div>{"".join(chunk)}</div></div>')
            chunk = []
    return '<div class="is-tiles">' + "".join(out) + "</div>"


def legend_html(has_labels):
    items = [f'<span><i style="width:46px;height:12px;background:linear-gradient(90deg,{T["ramp"][0]},{T["ramp"][1]})"></i>less &rarr; more likely</span>',
             f'<span><i style="width:14px;height:14px;box-shadow:0 0 0 2px {T["ink"]};border:1.5px solid {T["surface"]};box-sizing:border-box"></i>flagged (above your threshold)</span>']
    if has_labels:
        items.append(f'<span><i style="width:14px;height:5px;background:{T["truth"]};border-radius:2px"></i>real interface (from experiments)</span>')
    return '<div class="is-legend">' + "".join(items) + "</div>"


def logo_svg():
    cols = [ramp(v) for v in (0.05, 0.15, 0.5, 0.6, 0.35, 0.1)]
    rects = "".join(f'<rect x="{i * 9}" y="{8 if i in (2, 3) else 12}" width="7" height="{24 if i in (2, 3) else 20}" rx="2" fill="{c}"/>' for i, c in enumerate(cols))
    return (f'<svg width="54" height="42" viewBox="0 0 54 42" aria-hidden="true">{rects}'
            f'<rect x="18" y="36" width="16" height="4" rx="2" fill="{T["truth"]}"/></svg>')


# ---------------------------------------------------------------------------------------------------------------- top bar
def mark_svg(c: str) -> str:
    """The logo glyph: two strands meeting at one spot - the thing this app looks for."""
    return (f'<svg width="25" height="25" viewBox="0 0 24 24" fill="none" aria-hidden="true">'
            f'<path d="M5 4c0 5.2 14 4.8 14 10" stroke="{c}" stroke-width="2" stroke-linecap="round" opacity="0.6"/>'
            f'<path d="M5 20c0-5.2 14-4.8 14-10" stroke="{c}" stroke-width="2" stroke-linecap="round" opacity="0.6"/>'
            f'<circle cx="19" cy="14" r="3" fill="{c}"/>'
            f'<circle cx="5" cy="4" r="2" fill="{c}" opacity="0.75"/><circle cx="5" cy="20" r="2" fill="{c}" opacity="0.75"/></svg>')


def bar_html(frac: float) -> str:
    return f'<span class="is-bar"><i style="width:{max(0.0, min(float(frac), 1.0)) * 100:.1f}%"></i></span>'


METRIC_NAMES = {"accuracy": "Accuracy", "precision": "Precision", "recall": "Recall", "f1": "F-score",
                "mcc": "MCC", "pr_auc": "PR-AUC", "roc_auc": "ROC-AUC"}


def mrow(key: str, value: float) -> str:
    return (f'<div class="is-mrow"><span>{METRIC_NAMES.get(key, key)}</span>{bar_html(value)}'
            f'<b>{value:.3f}</b></div>')


def keep_nav():
    if ss.get("nav") is None:
        ss["nav"] = ss.get("_last_nav", NAV[0])


with st.container(key="topbar"):
    tc1, tc2, tc3 = st.columns([2.4, 2.9, 3.7], vertical_alignment="center")
    tc1.markdown(f'<div class="is-logo"><span class="m">{mark_svg(T["on_brand"])}</span><b>Bind<i>Spot</i></b></div>',
                 unsafe_allow_html=True)
    with tc2:
        with st.container(key="navpick"):
            st.segmented_control("Section", NAV, key="nav", on_change=keep_nav, label_visibility="collapsed")
    tc3.markdown('<div class="is-right"><span class="is-cite">Reference study: Kulkarni et al., 2025</span>'
                 f'<span class="is-vpill">DEMO · ESM-2 {ESM_SIZE}</span></div>', unsafe_allow_html=True)
nav = ss.get("nav") or NAV[0]
ss["_last_nav"] = nav

# ------------------------------------------------------------------------------------------------------------ page header
with st.container(key="pagehead"):
    st.markdown('<div class="is-eyebrow">Sequence-based analysis</div>'
                '<h1 class="is-h1">Protein interaction site prediction</h1>', unsafe_allow_html=True)
    hc1, hc2 = st.columns([3.4, 1.6], vertical_alignment="center")
    hc1.markdown('<div class="is-lede">Flag the residues of a protein that are likely to touch another protein, '
                 'from the sequence alone.</div>', unsafe_allow_html=True)
    hc2.markdown('<div class="is-status"><i></i>Demo model loaded</div>', unsafe_allow_html=True)

# ------------------------------------------------------------------------------------------------------------- other tabs
if nav == NAV[1]:                                                                                                 # Method
    with st.container(key="panel"):
        st.markdown('<div class="is-sec">How a prediction is made</div>'
                    f'<div class="is-sub">Sequence in, one probability per residue out. {META["n_features"]} features per residue.</div>'
                    '<div class="is-steps">'
                    '<div><div><b>Read the sequence</b><span>Plain letters or FASTA, 20 to '
                    f'{MAX_LEN} standard amino acids. Up to 5 sequences at once.</span></div></div>'
                    f'<div><div><b>Embed it with ESM-2 {ESM_SIZE}</b><span>A protein language model turns every residue into '
                    f'{ESM_DIM} numbers that carry its chemical and evolutionary context.</span></div></div>'
                    '<div><div><b>Add the simple signals</b><span>Amino-acid composition of the chain, chain length and '
                    'each residue\'s relative position.</span></div></div>'
                    f'<div><div><b>Score with XGBoost</b><span>Gradient-boosted trees trained on {META["trained_on"]}, '
                    f'stopped at round {META["best_iteration"]}.</span></div></div>'
                    '<div><div><b>Cut at the operating point</b><span>Residues above the chosen probability are flagged. '
                    'SHAP then says which feature families pushed each score up or down.</span></div></div>'
                    '</div>', unsafe_allow_html=True)
        st.markdown('<div class="is-lab">What this demo leaves out</div>'
                    '<div class="is-strip">The research model in this project adds <b>relative solvent accessibility</b> from a 3D '
                    'structure, which lifts MCC from 0.27 to 0.37. A pasted sequence has no structure, so the demo cannot use it. '
                    'PSSM and secondary structure are likewise absent here.</div>', unsafe_allow_html=True)
    st.stop()

if nav == NAV[2]:                                                                                             # Benchmarks
    fin = final_eval()
    METRIC_KEYS = ("accuracy", "precision", "recall", "f1", "mcc", "pr_auc")
    with st.container(key="panel"):
        st.markdown('<div class="is-sec">Held-out performance</div>'
                    '<div class="is-sub">70 whole proteins the models never saw while learning. Whole proteins are held out, '
                    'not random residues.</div>', unsafe_allow_html=True)
        b1, b2 = st.columns(2, gap="large")
        with b1:
            st.markdown(f'<div class="is-lab">This demo · sequence only · {META["n_features"]} features</div>'
                        + "".join(mrow(k, float(META["test_metrics_at_threshold"][k])) for k in METRIC_KEYS),
                        unsafe_allow_html=True)
        with b2:
            e = fin.get("ensemble", {})
            if e:
                st.markdown(f'<div class="is-lab">Research model · + RSA · {fin["n_features"]} features</div>'
                            + "".join(mrow(k, float(e[k])) for k in METRIC_KEYS), unsafe_allow_html=True)
            else:
                st.markdown('<div class="is-lab">Research model · + RSA</div>'
                            '<div class="is-strip">results/final_evaluation.json is not in this checkout.</div>',
                            unsafe_allow_html=True)
        st.markdown('<div class="is-strip">The reference study reports accuracy 0.831 and MCC 0.305, but on a <b>random residue '
                    'split</b>, where residues of the same protein sit on both sides. This project\'s own leakage test puts that '
                    'inflation at about +0.14 MCC, so those numbers are not comparable with the ones above. Accuracy is a weak '
                    'headline here: flagging nothing already scores about 0.85.</div>', unsafe_allow_html=True)
    st.stop()

# ----------------------------------------------------------------------------------------------------------- Predict flow
step_label = ss.get("step") or STEPS[0]
if STEPS.index(step_label) > 0:
    with st.container(key="stepper"):
        step_label = st.segmented_control("Step", STEPS, key="step", on_change=keep_step, label_visibility="collapsed",
                                          width="stretch") or STEPS[0]
step = STEPS.index(step_label)
ss["_last_step"] = step_label

# --------------------------------------------------------------------------------------------- which protein(s) are active
source = ss.get("source") or SRC_TEST
records = []
if source == SRC_TEST:
    d = HELD[ss["pid"]]
    pid = ss["pid"]
    records = [{"name": pid, "seq": d["seq"], "labels": d["labels"], "p": d["p"], "kind": "held"}]

# =========================================================================================================== STEP 1
if step == 0:
    stats, held_dset = dataset_stats()
    dset = ss.get("dset")

    # -- benchmark dataset: which held-out proteins the picker below offers, and what that subset contains
    with st.container(key="dsetcard"):
        dc1, dc2 = st.columns([2.9, 2.2], vertical_alignment="center")
        with dc1:
            lc1, lc2 = st.columns([1.4, 3], vertical_alignment="center")
            lc1.markdown('<div class="is-sec" style="font-size:0.95rem">Benchmark dataset</div>', unsafe_allow_html=True)
            with lc2:
                with st.container(key="dsetpick"):
                    st.pills("Benchmark dataset", DSETS, key="dset", label_visibility="collapsed")
        s = stats[dset or "__all__"]
        dc2.markdown(f'<div class="is-stats"><b>{s["n"]}</b> proteins &nbsp; <b>{s["res"]:,}</b> residues &nbsp; '
                     f'<em>{s["pos"]:,}</em> Label 1</div>', unsafe_allow_html=True)

        opts = [p for p in HELD if dset is None or held_dset.get(p) == dset]
        if ss.get("pid") not in opts:
            ss["pid"] = opts[0]
        pc1, pc2 = st.columns([3.1, 1.3], vertical_alignment="bottom")
        pc1.selectbox(f"Held-out protein  ·  {len(opts)} available, each with the real answer known", opts, key="pid",
                      format_func=lambda k: f"{k}  ·  {len(HELD[k]['seq'])} residues  ·  {int(HELD[k]['labels'].sum())} real sites")
        pc2.button("Load into the box", key="go_test", on_click=load_pid, width="stretch")

    # -- 1. protein sequence
    with st.container(key="seqcard"):
        sc1, sc2 = st.columns([3, 1.15], vertical_alignment="center")
        sc1.markdown('<div class="is-sec">1. Protein sequence</div>'
                     '<div class="is-sub">Paste an amino acid sequence, as plain letters or in FASTA format</div>',
                     unsafe_allow_html=True)
        with sc2:
            with st.popover("Upload FASTA", width="stretch"):
                up = st.file_uploader("FASTA file", type=["fasta", "fa", "faa", "fas", "seq", "txt"], key="fasta_up",
                                      label_visibility="collapsed")
                if up is not None and ss.get("_up_id") != up.file_id:
                    ss["_up_id"] = up.file_id
                    ss["seq_text"] = up.getvalue().decode("utf-8", "replace")[:200_000]
                    ss["loaded"], ss["source"], ss["paste_errors"] = None, SRC_OWN, []
        st.text_area("Protein sequence", height=190, key="seq_text", on_change=on_text, label_visibility="collapsed",
                     placeholder=f">my_protein\nMKTAYIAKQRQISFVKSHFSRQ...   (20 to {MAX_LEN} residues, standard amino acids)")
        known = ss.get("seq_text", "") and ss.get("seq_text") == ss.get("loaded")
        fc1, fc2 = st.columns([3, 1.15], vertical_alignment="center")
        fc1.markdown(f'<div class="is-foot">{seq_len(ss.get("seq_text", "")):,} residues'
                     + ('  ·  <em>benchmark protein, real answer known</em>' if known else '') + '</div>',
                     unsafe_allow_html=True)
        with fc2:
            st.button("Load example", key="use_example", on_click=load_example, width="stretch",
                      help="Ubiquitin: a 76-residue protein that is not in the benchmark")
        for e in ss.get("paste_errors", []):
            st.error(e)

    # -- 2. prediction settings
    with st.container(key="setcard"):
        st.markdown('<div class="is-sec">2. Prediction settings</div>'
                    '<div class="is-sub">Choose how freely the model should flag a residue</div>'
                    '<div class="is-lab">Operating point</div>', unsafe_allow_html=True)
        with st.container(key="oppick"):
            st.segmented_control("Operating point", OP_OPTS, key="op", on_change=keep_op, label_visibility="collapsed",
                                 width="stretch")
        ss["_last_op"] = ss.get("op") or OP_OPTS[0]
        o = OP[OP_BY_LABEL.get(ss.get("op"), OP_NAMES[0])]
        same = f'the same either way (MCC {OP[OP_NAMES[0]]["mcc"]:.2f})' if round(OP[OP_NAMES[0]]["mcc"], 2) == \
            round(OP[OP_NAMES[1]]["mcc"], 2) else \
            f'MCC {OP[OP_NAMES[0]]["mcc"]:.2f} against {OP[OP_NAMES[1]]["mcc"]:.2f}'
        st.markdown(f'<div class="is-strip">Both are the <b>same model</b> at a different cut-off — XGBoost on ESM-2 {ESM_SIZE} '
                    f'embeddings — so overall quality is {same}. The cut-off decides how many residues get flagged: '
                    f'{o["share"] * 100:.0f}% of them at this setting.</div>'
                    '<div class="is-lab">Class balancing</div>'
                    '<div class="is-strip">Trained <b>unbalanced</b>. CTGAN balancing was tested on this data and gave no '
                    'measurable gain once whole proteins were held out, so it is not offered here.</div>'
                    '<div class="is-lab">Features included</div>'
                    f'<div class="is-strip"><b>ESM-2 {ESM_SIZE} embedding</b> ({ESM_DIM} numbers per residue), amino-acid '
                    f'composition, chain length and position in the chain — {META["n_features"]} features per residue. '
                    'PSSM, secondary structure and solvent accessibility need a database search or a 3D structure, which a '
                    'pasted sequence does not have.</div>', unsafe_allow_html=True)
        st.button("Run prediction", type="primary", key="predict", on_click=on_run, width="stretch")
    st.stop()

# --------------------------------------------------------------------------------------------- score pasted sequences
if source == SRC_OWN:
    for nm, sq in ss.get("pasted", []):
        if validate_sequence(sq):
            continue
        with st.spinner(f"Scanning {nm} ({len(sq)} residues)..."):
            r = score_pasted(sq)
        records.append({"name": nm, "seq": sq, "labels": None, "p": r["p"], "kind": "pasted", "contrib": r})
    skipped = [e for e in ss.get("paste_errors", []) if not e.startswith("Paste a sequence")]
    if skipped:
        st.warning("Skipped: " + " · ".join(skipped))
    if ss.get("pasted_n", 0) > 5:
        st.warning(f"You pasted {ss['pasted_n']} sequences; this demo scores the first 5.")

if not records:
    st.markdown('<div class="is-card is-empty"><b>Nothing to show yet</b><span>Choose a test protein or paste your own sequence first.</span></div>',
                unsafe_allow_html=True)
    st.button("◀  Go to step 1", on_click=go, args=(0,), key="back_empty")
    st.stop()

if len(records) > 1:
    names = [r["name"] for r in records]
    if ss.get("active") not in names:
        ss.pop("active", None)
    pick = st.segmented_control("Sequence", names, default=names[0], key="active") or names[0]
    rec = records[names.index(pick)]
else:
    rec = records[0]
seq, p, labels, name = rec["seq"], rec["p"], rec["labels"], rec["name"]
n = len(seq)
thr = float(ss.get("thr", DEFAULT_THR))

# =========================================================================================================== STEP 2
if step == 1:
    flagged = p >= thr
    top = np.argsort(-p)[:3]
    hot = ", ".join(f"{i + 1} {seq[i]}" for i in top)
    extra = ""
    if labels is not None:
        tp = int((flagged & (labels == 1)).sum())
        extra = (f'<span class="is-chip"><i style="background:{T["truth"]}"></i>found {tp} of {int(labels.sum())} real interface residues</span>'
                 + (f'<span class="is-chip"><i style="background:{T["accent"]}"></i>{tp / int(flagged.sum()) * 100:.0f}% of flags are correct</span>'
                  if flagged.any() else f'<span class="is-chip"><i style="background:{T["accent"]}"></i>nothing flagged: try a lower threshold</span>'))
    st.markdown(f'<div class="is-result"><div class="is-big">{int(flagged.sum())}</div><div><div class="t">{"residue" if int(flagged.sum()) == 1 else "residues"} of {name} {"is" if int(flagged.sum()) == 1 else "are"} likely to touch another protein</div>'
                f'<div class="s">out of {n} residues · strongest hotspots: {hot}</div>{extra}</div></div>', unsafe_allow_html=True)

    with st.container(border=True):
        st.markdown("**Your protein, residue by residue**")
        st.markdown(legend_html(labels is not None), unsafe_allow_html=True)
        st.markdown(tiles_html(seq, p, thr, labels == 1 if labels is not None else None), unsafe_allow_html=True)

    c1, c2 = st.columns([2, 1], vertical_alignment="center")
    with c1:
        st.slider("Flag residues with a probability of at least", 0.05, 0.60, step=0.01, key="thr",
                  help="Lower = finds more interface residues but also more false alarms. Higher = fewer, more confident flags.")
    with c2:
        cv = threshold_curve()
        at = cv.iloc[(cv["threshold"] - thr).abs().argmin()]
        with st.popover("What does this setting do?", width="stretch"):
            st.markdown(f"Across the 70 test proteins, at **{thr:.2f}**: **{at.precision * 100:.0f}%** of flagged residues are real interface residues "
                        f"and **{at.recall * 100:.0f}%** of real ones are found. The default {DEFAULT_THR:.2f} was chosen on validation data.")
            long = cv[cv["threshold"].between(0.05, 0.6)].melt("threshold", ["precision", "recall"], "metric", "value")
            long["metric"] = long["metric"].map({"precision": "flags that are correct", "recall": "real sites found"})
            dom = ["flags that are correct", "real sites found"]
            ln = alt.Chart(long).mark_line(strokeWidth=2.2, clip=True).encode(
                x=alt.X("threshold:Q", title="Threshold", scale=alt.Scale(domain=[0.05, 0.6], nice=False)),
                y=alt.Y("value:Q", title=None, axis=alt.Axis(format="%"), scale=alt.Scale(domain=[0, 1])),
                color=alt.Color("metric:N", scale=alt.Scale(domain=dom, range=[T["model"], T["truth"]]), legend=alt.Legend(title=None)),
                strokeDash=alt.StrokeDash("metric:N", scale=alt.Scale(domain=dom, range=[[1, 0], [6, 3]]), legend=None),
                tooltip=[alt.Tooltip("threshold:Q", format=".2f"), alt.Tooltip("metric:N"), alt.Tooltip("value:Q", format=".0%")])
            rule = alt.Chart(pd.DataFrame({"x": [thr]})).mark_rule(color=T["muted"], strokeDash=[5, 4]).encode(x="x:Q")
            st.altair_chart(style(alt.layer(ln, rule).properties(height=200)), theme=None, width="stretch")

    with st.expander("Interactive chart: probability along the chain"):
        df = residue_df(seq, p, labels, thr)
        ev = st.altair_chart(profile_chart(df, thr, labels is not None, max(0.6, float(p.max()) * 1.12)), theme=None, on_select="rerun",
                             selection_mode=["brush"], key=f"map_{name}", width="stretch")
        brush = (ev.selection.get("brush") or {}).get("position") if ev and ev.selection else None
        if brush:
            a, b = int(np.ceil(brush[0])), int(np.floor(brush[1]))
            sub = df[(df["position"] >= a) & (df["position"] <= b)]
            if len(sub):
                m1, m2, m3 = st.columns(3)
                m1.metric(f"Residues {a}-{b}: mean probability", f"{sub['probability'].mean():.2f}")
                m2.metric("Flagged", f"{int(sub['flagged'].sum())} of {len(sub)}")
                m3.metric("Real interface" if labels is not None else "Highest", f"{int(sub['known'].sum())} of {len(sub)}" if labels is not None else f"{sub['probability'].max():.2f}")
        else:
            st.caption("Hover for a residue; drag across the chart to summarise a region.")
        if labels is not None and labels.sum() > 0:
            st.caption(f"Ranking quality inside this protein: average precision {average_precision_score(labels, p):.2f} (random would be {labels.mean():.2f}).")

    with st.expander("Table and download"):
        full = residue_df(seq, p, labels, thr)[["position", "residue", "probability", "flagged", "known"]].round({"probability": 4})
        if labels is None:
            full = full.drop(columns="known")
        st.dataframe(full.sort_values("probability", ascending=False).head(25), hide_index=True)
        st.download_button("Download every residue (CSV)", full.to_csv(index=False).encode(), f"{name}_interface_predictions.csv", "text/csv")

    st.markdown(f'<div class="is-note">Research prototype: on 70 test proteins about {META["test_metrics_at_threshold"]["precision"] * 100:.0f}% of flagged residues '
                f'are real interface residues. Short proteins get more flags. Do not use it for clinical or lab decisions.</div>', unsafe_allow_html=True)
    b1, _, b2 = st.columns([1, 2, 1])
    b1.button("◀  Change protein", on_click=go, args=(0,), key="back_1", width="stretch")
    b2.button("Why these residues?  ▶", type="primary", on_click=go, args=(2,), key="next_2", width="stretch")

# =========================================================================================================== STEP 3
if step == 2:
    c = rec["contrib"] if rec["kind"] == "pasted" else contrib_held_out(name)
    order = np.argsort(-p)
    wkey = f"why_{name}"
    ss.setdefault(wkey, int(order[0]) + 1)
    ss[wkey] = min(max(int(ss[wkey]), 1), n)
    hkey, hot_opts = f"hot_{name}", [f"{i + 1} {seq[i]}" for i in order[:6]]
    if ss.get(hkey) not in hot_opts or ss.get(hkey) != f"{ss[wkey]} {seq[ss[wkey] - 1]}":
        ss[hkey] = None                        # a stale pill stays highlighted after the slider moves elsewhere
    st.markdown(f"### Why does the model flag a residue in {name}?")
    st.pills("Quick pick: strongest hotspots", hot_opts, key=hkey,
             on_change=lambda: ss.update({wkey: int(ss[hkey].split()[0])}) if ss.get(hkey) else None)
    pos = st.slider("Or choose any residue", 1, n, key=wkey)
    i = pos - 1
    fam, bias = c["fam"][i], c["bias"]
    avg = 1 / (1 + np.exp(-bias))
    biggest = FAMILIES[int(np.argmax(np.abs(fam)))]
    biggest = biggest if biggest.startswith("ESM") else biggest.lower()
    direction = "raises" if fam[int(np.argmax(np.abs(fam)))] > 0 else "lowers"
    known_txt = ""
    if labels is not None:
        known_txt = f" · experiments say: {'real interface residue' if labels[i] == 1 else 'not an interface residue'}"
    st.markdown(f'<div class="is-result"><div class="is-big">{p[i]:.2f}</div><div><div class="t">Residue {pos} ({seq[i]}): interface probability</div>'
                f'<div class="s">An average residue scores {avg:.2f}. The biggest influence is the <b>{biggest}</b>, which {direction} it{known_txt}.</div></div></div>',
                unsafe_allow_html=True)

    with st.container(border=True):
        # One hue: direction is read from the zero line and the signed labels. A second colour would have to be rust (the only other
        # validated data hue), and rust means "what experiments say" everywhere else in the app.
        cdf = pd.DataFrame({"family": FAMILIES, "push": fam})
        cdf["text"] = cdf["push"].map(lambda v: f"{v:+.2f}")
        bars = alt.Chart(cdf).mark_bar(cornerRadiusEnd=4, height=26, color=T["model"]).encode(
            y=alt.Y("family:N", sort=FAMILIES, title=None, axis=alt.Axis(labelLimit=220, labelFontSize=12)),
            x=alt.X("push:Q", title="effect on the score (log-odds)", scale=alt.Scale(nice=True)),
            tooltip=[alt.Tooltip("family:N", title="Inputs"), alt.Tooltip("push:Q", format="+.3f", title="Effect")])
        lbl = alt.layer(   # value labels just past the bar end: right of positive bars, left of negative ones
            alt.Chart(cdf[cdf["push"] >= 0]).mark_text(align="left", dx=5, color=T["ink2"], fontSize=11).encode(y=alt.Y("family:N", sort=FAMILIES), x="push:Q", text="text:N"),
            alt.Chart(cdf[cdf["push"] < 0]).mark_text(align="right", dx=-5, color=T["ink2"], fontSize=11).encode(y=alt.Y("family:N", sort=FAMILIES), x="push:Q", text="text:N"))
        zero = alt.Chart(pd.DataFrame({"x": [0]})).mark_rule(color=T["zero"], strokeWidth=1.5).encode(x="x:Q")
        sides = alt.Chart(pd.DataFrame({"x": [0, 0], "t": ["\u2190 lowers the score", "raises the score \u2192"], "a": ["right", "left"]}))
        sides = alt.layer(*[sides.transform_filter(alt.datum.a == a).mark_text(align=a, dx=-6 if a == "right" else 6, dy=-4, baseline="bottom",
                                                                               fontSize=11, fontWeight=600, color=T["ink2"])
                           .encode(x="x:Q", y=alt.value(0), text="t:N") for a in ("right", "left")])
        st.markdown("**What pushed the score up or down**")
        st.altair_chart(style(alt.layer(bars, lbl, zero, sides).properties(height=180, padding={"right": 44, "left": 8, "top": 22, "bottom": 6})), theme=None, width="stretch")
        lo, hi = max(1, pos - 10), min(n, pos + 10)
        st.markdown(f"**Its neighbourhood** (residues {lo}-{hi})")
        st.markdown(tiles_html(seq[lo - 1:hi], p[lo - 1:hi], thr, (labels[lo - 1:hi] == 1) if labels is not None else None, start=lo, sel=pos), unsafe_allow_html=True)
        st.caption(f"The language-model bar sums {ESM_DIM} numbers that describe the residue's context in the chain; none has a meaning on its own. "
                   "These are the model's reasons, not proof of why a residue binds.")

    with st.expander("How the model works and how good it is"):
        fi = family_importance()
        st.markdown(f"""
1. **Sequence** - the 20 standard amino acids, up to {MAX_LEN} residues.
2. **ESM-2 protein language model** ({ESM_SIZE} parameters) turns each residue into {ESM_DIM} numbers describing its context{" (plus the average of those numbers over nearby residues)" if N_CTX else ""}.
3. **Chain context** - amino-acid mix of the whole chain, its length and the residue's position (22 numbers).
4. **XGBoost** turns those {META["n_features"]} numbers into one probability per residue.

On average the model relies on: """ + ", ".join(f"{f if f.startswith('ESM') else f.lower()} {s * 100:.0f}%" for f, s in zip(fi["families"], fi["share"])) + ".")
        m = META["test_metrics_at_threshold"]
        st.markdown(f"""
**How good is it?** On 70 test proteins at threshold {META['threshold']:.2f}: MCC {m['mcc']:.2f}, PR-AUC {m['pr_auc']:.2f},
precision {m['precision']:.2f}, recall {m['recall']:.2f}. Trained on 352 benchmark proteins (DeepPPISP).

**Know the limits**
- It does not know the partner protein, so it predicts any interface the protein might have.
- Short chains score higher on average, so a short protein can get many flags.
- Quality varies a lot between proteins; scores are for ranking residues, not calibrated chances.
""")
    b1, _ = st.columns([1, 3])
    b1.button("◀  Back to the result", on_click=go, args=(1,), key="back_2", width="stretch")
