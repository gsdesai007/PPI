"""Samyoga: predict protein-protein interface residues from a sequence.   Run:  python -m streamlit run app/streamlit_app.py

Seven pages behind a sidebar: Home Dashboard (what the model scores, and the benchmark it is measured on), PPI Prediction
(sequence in), Prediction Results (probability, classification and confidence per residue), Visualization (the prediction on
the crystal structure, for a benchmark protein), Model Performance (held-out metrics, ROC, confusion matrix, demo against the
research model), SHAP Explainability (which feature families move a score, globally and for one residue) and Prediction
History (previous runs, reloaded from results/prediction_history.json).

Sequence-only demo model: ESM-2 embeddings + amino-acid composition + chain length + relative position, XGBoost.
Held-out performance of this saved model (70 proteins, models/demo_model_S_meta.json): MCC 0.26, PR-AUC 0.40
-> a research prototype, not a validated predictor. The research model reaches MCC 0.37 only by adding RSA, which needs a
3D structure, so this sequence-only demo cannot use it.

Design: sd's "PPI-Bench" Material 3 palette (primary teal #005C55, tertiary rust, surfaces #F7FAF8) with Archivo headlines,
Reddit Sans body text and Source Code Pro residues. Teal = what the model says, rust = what experiments say, in every view.
Both data colours pass the dataviz checks (lightness band, chroma, colour-vision separation, >= 3:1) on the light and the dark
chart surface; every text pair is >= 4.5:1 in both themes. The dark theme is derived from the same tonal palettes.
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
import streamlit.components.v1 as components

from inference import (MAX_LEN, families, family_contributions, features_S, load_demo_model, load_esm, parse_fasta,
                       validate_sequence)

st.set_page_config(page_title="Samyoga", page_icon=None, layout="wide", initial_sidebar_state="expanded")

# ----------------------------------------------------------------------------------------------------------- design tokens
# PPI-Bench palette (Material 3). Light values come from the palette; dark values are the matching Material 3 dark-scheme tones
# of the same tonal palettes. Every text token is >= 4.5:1 on its surface. Data colours (model, truth) are identical in both
# modes and validated on both chart surfaces: teal #0D9488 (one step lighter than the palette's #0F766E, whose chroma is too low
# to read as a hue in charts) and rust #9C573A. As TEXT the rust is only 3.1:1 on the dark card, so note_ink carries it there.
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
PMAX = 0.6                     # probability that maps to the strongest tile colour (fixed, so proteins stay comparable)
# CSS colours resolve in the browser with light-dark(), keyed to .stApp's live color-scheme, so the page follows a theme switch
# instantly (Streamlit does not rerun the script on a theme change; the hook further down reruns once for the charts).
V = {k: f"var(--is-{k.replace('_', '-')})" for k, v in LIGHT.items() if isinstance(v, str)}
CSS_VARS = " ".join(f"--is-{k.replace('_', '-')}: light-dark({LIGHT[k]}, {DARK[k]});" for k in V)

PAGES = ["Home Dashboard", "PPI Prediction", "Prediction Results", "Visualization",
         "Model Performance", "SHAP Explainability", "Prediction History"]
HOME, PREDICT, RESULTS, VISUAL, PERF, SHAP, HISTORY = PAGES
ICONS = {HOME: "dashboard", PREDICT: "biotech", RESULTS: "table_chart", VISUAL: "view_in_ar",
         PERF: "insights", SHAP: "lightbulb", HISTORY: "history"}
NEEDS_RUN = (RESULTS, VISUAL, SHAP)        # pages that have nothing to show until a prediction has been made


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


def glyph_mask() -> str:
    """The same glyph as a CSS mask: the colour then comes from background-color, so it follows the theme."""
    return ("data:image/svg+xml,"
            "%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none'%3E"
            "%3Cpath d='M5 4c0 5.2 14 4.8 14 10' stroke='black' stroke-width='2' stroke-linecap='round' opacity='.6'/%3E"
            "%3Cpath d='M5 20c0-5.2 14-4.8 14-10' stroke='black' stroke-width='2' stroke-linecap='round' opacity='.6'/%3E"
            "%3Ccircle cx='19' cy='14' r='3' fill='black'/%3E"
            "%3Ccircle cx='5' cy='4' r='2' fill='black' opacity='.75'/%3E"
            "%3Ccircle cx='5' cy='20' r='2' fill='black' opacity='.75'/%3E%3C/svg%3E")


def mark_svg(c: str, size: int = 26) -> str:
    """The logo glyph: two strands meeting at one spot - the thing this app looks for."""
    return (f'<svg width="{size}" height="{size}" viewBox="0 0 24 24" fill="none" aria-hidden="true">'
            f'<path d="M5 4c0 5.2 14 4.8 14 10" stroke="{c}" stroke-width="2" stroke-linecap="round" opacity="0.6"/>'
            f'<path d="M5 20c0-5.2 14-4.8 14-10" stroke="{c}" stroke-width="2" stroke-linecap="round" opacity="0.6"/>'
            f'<circle cx="19" cy="14" r="3" fill="{c}"/>'
            f'<circle cx="5" cy="4" r="2" fill="{c}" opacity="0.75"/><circle cx="5" cy="20" r="2" fill="{c}" opacity="0.75"/></svg>')


GLYPH = glyph_mask()
st.markdown(f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Archivo:wght@600;700&family=Reddit+Sans:wght@400;500;600;700&family=Source+Code+Pro:wght@500;600;700&display=swap');
.stApp {{ {CSS_VARS} }}
html, body, [class*="st-"], .stApp {{ font-family: "Reddit Sans", system-ui, "Segoe UI", sans-serif; }}
[data-testid="stIconMaterial"], [data-testid="stIconMaterial"] * {{ font-family: "Material Symbols Rounded" !important; }}
.stApp h1, .stApp h2, .stApp h3, .is-h1, .is-metric b, .is-big {{ font-family:"Archivo","Reddit Sans",system-ui,sans-serif; font-weight:700; letter-spacing:-0.02em; }}
code, pre, .is-t, .is-mono {{ font-family:"Source Code Pro", ui-monospace, "Cascadia Mono", Consolas, monospace; }}
.block-container {{ padding-top:3.4rem; padding-bottom:3rem; max-width:1180px; }}
/* Streamlit's own top-right toolbar (Deploy, the three-dot menu) is not part of this app. The header stays as empty space,
   because the sidebar's expand arrow and the corner wordmark sit in that strip. */
[data-testid="stAppDeployButton"], [data-testid="stMainMenu"], [data-testid="stToolbarActions"] {{ display:none !important; }}
[data-testid="stHeader"] {{ background:transparent !important; }}

/* ------------------------------------------------------------------------------------------------------------ sidebar */
[data-testid="stSidebar"] {{ background:{V['surface']}; border-right:1px solid {V['border']}; }}
[data-testid="stSidebar"] > div:first-child {{ padding-top:1.1rem; }}
[data-testid="stSidebarContent"] {{ padding:0 14px; }}
/* the wordmark is a button, so it takes you home; the glyph is a mask, so it follows the theme colour */
.st-key-logo_home button, .st-key-logo_corner button {{ background:transparent !important; border:none !important;
  box-shadow:none !important; display:flex !important; justify-content:flex-start !important;
  padding:3px 12px !important; min-height:40px; border-radius:9px !important; }}
.st-key-logo_home button > div, .st-key-logo_corner button > div {{ justify-content:flex-start !important;
  text-align:left !important; }}
.st-key-logo_home button p, .st-key-logo_corner button p {{ font-family:"Archivo",system-ui,sans-serif;
  font-weight:700; font-size:1.2rem; letter-spacing:-0.025em; color:{V['ink']} !important; white-space:nowrap;
  text-align:left; width:100%; }}
.st-key-logo_home button p::before, .st-key-logo_corner button p::before {{ content:""; display:inline-block;
  width:25px; height:25px; margin-right:10px; vertical-align:-6px; background-color:{V['brand']};
  -webkit-mask:url("{GLYPH}") no-repeat center / contain; mask:url("{GLYPH}") no-repeat center / contain; }}
.st-key-logo_home button:hover, .st-key-logo_corner button:hover {{ background:{V['soft']} !important; transform:none; }}
.st-key-logo_home {{ margin-bottom:14px; }}
/* only while the sidebar is tucked away: the name stays in the top-left corner */
.st-key-logo_corner {{ display:none; }}
[data-testid="stSidebar"][data-collapsed="true"] ~ div .st-key-logo_corner {{ display:block;
  position:fixed; top:9px; left:50px; z-index:999991; }}
/* the page picker drawn as nav rows: the radio dot is hidden, the label is the row */
.st-key-nav [role="radiogroup"] {{ gap:3px !important; }}
.st-key-nav label[data-testid="stRadioOption"] {{ width:100%; border-radius:10px; padding:9px 12px !important;
  margin:0 !important; transition:background 120ms ease; }}
.st-key-nav label[data-testid="stRadioOption"] > div > div:first-child {{ display:none !important; }}   /* the radio dot */
.st-key-nav label p {{ font-size:0.95rem; font-weight:500; color:{V['ink2']}; display:flex; align-items:center; gap:11px; }}
.st-key-nav label:hover {{ background:{V['soft']}; }}
.st-key-nav label[data-selected="true"] {{ background:{V['brand']}; }}
.st-key-nav label[data-selected="true"] p {{ color:{V['on_brand']}; font-weight:600; }}
.is-ready {{ border:1px solid {V['border']}; border-radius:12px; padding:11px 13px; margin-top:22px; background:{V['page']}; }}
.is-ready b {{ display:flex; align-items:center; gap:8px; font-size:0.88rem; font-weight:600; color:{V['ink']}; }}
.is-ready b i {{ width:8px; height:8px; border-radius:50%; background:{V['accent']}; flex:0 0 auto; }}
.is-ready span {{ display:block; font-family:"Source Code Pro",monospace; font-size:0.74rem; color:{V['muted']}; margin-top:5px; }}

/* ------------------------------------------------------------------------------------------------------- page header */
.is-eyebrow {{ font-family:"Source Code Pro",monospace; font-size:0.75rem; font-weight:600; letter-spacing:0.15em;
  color:{V['brand']}; text-transform:uppercase; margin-bottom:9px; }}
.is-eyebrow a {{ color:{V['muted']}; text-decoration:none; }}
.is-h1 {{ font-size:2.1rem; line-height:1.12; color:{V['ink']}; margin:0 0 9px 0; }}
.is-sub {{ color:{V['ink2']}; font-size:0.98rem; }}
.is-meta {{ display:flex; align-items:center; flex-wrap:wrap; gap:14px; color:{V['ink2']}; font-size:0.95rem; margin-top:4px; }}
.is-meta .sep {{ color:{V['muted']}; }}
.is-badge {{ display:inline-flex; align-items:center; gap:6px; background:{V['soft']}; color:{V['brand']};
  border-radius:999px; padding:4px 11px; font-size:0.83rem; font-weight:600; }}

/* ---------------------------------------------------------------------------------------------------------- cards */
[class*="st-key-card"] {{ background:{V['surface']}; border:1px solid {V['border']}; border-radius:14px;
  padding:17px 20px 19px 20px; height:100%; }}
.is-ct {{ font-family:"Archivo",system-ui,sans-serif; font-weight:700; font-size:1rem; color:{V['ink']}; margin-bottom:3px; }}
.is-cs {{ color:{V['muted']}; font-size:0.86rem; }}
.is-metric {{ background:{V['surface']}; border:1px solid {V['border']}; border-radius:14px; padding:15px 18px 17px 18px; }}
.is-metric span {{ display:block; font-family:"Source Code Pro",monospace; font-size:0.72rem; font-weight:600;
  letter-spacing:0.11em; text-transform:uppercase; color:{V['muted']}; margin-bottom:7px; }}
.is-metric b {{ display:block; font-size:2rem; line-height:1; color:{V['ink']}; }}
.is-note {{ background:{V['note_bg']}; color:{V['note_ink']}; border-radius:10px; padding:10px 13px; font-size:0.84rem; line-height:1.5; }}
.is-strip {{ background:{V['page']}; border:1px solid {V['grid']}; border-radius:10px; padding:11px 14px; font-size:0.87rem;
  color:{V['ink2']}; line-height:1.55; }}
.is-strip b {{ color:{V['ink']}; font-weight:600; }}
.is-lab {{ font-family:"Source Code Pro",monospace; font-size:0.71rem; font-weight:600; letter-spacing:0.12em;
  text-transform:uppercase; color:{V['muted']}; margin:2px 0 7px 0; }}
.is-count {{ font-family:"Source Code Pro",monospace; font-size:0.8rem; color:{V['muted']}; text-align:right; }}
.is-bul {{ margin:9px 0 0 0; padding-left:17px; color:{V['ink2']}; }}
.is-bul li {{ font-size:0.85rem; line-height:1.65; margin:0; }}

/* ------------------------------------------------------------------------------------------------- residue map tiles */
.is-legend {{ display:flex; flex-wrap:wrap; gap:7px 20px; font-size:0.82rem; color:{V['ink2']}; align-items:center; justify-content:flex-end; }}
.is-legend i {{ display:inline-block; vertical-align:middle; margin-right:7px; border-radius:4px; }}
.is-scale {{ display:flex; align-items:center; gap:8px; font-family:"Source Code Pro",monospace; font-size:0.72rem; color:{V['muted']}; }}
.is-scale u {{ display:block; width:92px; height:9px; border-radius:5px; text-decoration:none;
  background:linear-gradient(90deg, {T['ramp'][0]}, {T['ramp'][1]}); }}
.is-rows {{ margin-top:14px; }}
.is-row {{ display:flex; align-items:center; gap:12px; margin-bottom:9px; }}
.is-row small {{ font-family:"Source Code Pro",monospace; font-size:0.72rem; color:{V['muted']}; width:28px; flex:0 0 auto;
  font-variant-numeric:tabular-nums; }}
.is-row small.r {{ text-align:right; }}
.is-row div {{ display:flex; gap:4px; flex:1 1 auto; flex-wrap:nowrap; }}
.is-t {{ flex:1 1 0; min-width:0; height:30px; display:inline-flex; align-items:center; justify-content:center; border-radius:6px;
  font-size:13px; font-weight:500; border-bottom:4px solid transparent; }}
.is-t.f {{ font-weight:700; box-shadow:inset 0 0 0 1.5px {V['surface']}, 0 0 0 2px {V['ink']}; }}
.is-t.k {{ border-bottom-color:{V['truth']}; }}
.is-t.is-hl {{ box-shadow:inset 0 0 0 1.5px {V['surface']}, 0 0 0 3px {V['brand']}; }}

/* --------------------------------------------------------------------------------------------------------- hotspots */
.is-tbl {{ width:100%; border-collapse:collapse; margin-top:10px; }}
.is-tbl th {{ text-align:left; font-family:"Source Code Pro",monospace; font-size:0.69rem; font-weight:600; letter-spacing:0.1em;
  text-transform:uppercase; color:{V['muted']}; padding:0 0 8px 0; border-bottom:1px solid {V['grid']}; }}
.is-tbl th.r, .is-tbl td.r {{ text-align:right; }}
.is-tbl td {{ padding:7px 0; border-bottom:1px solid {V['grid']}; font-size:0.9rem; color:{V['ink2']}; }}
.is-tbl tr:last-child td {{ border-bottom:none; }}
.is-tbl td.r {{ font-family:"Source Code Pro",monospace; font-weight:600; color:{V['brand']}; }}
.is-mrow {{ display:grid; grid-template-columns:minmax(0,164px) minmax(56px,1fr) 56px; align-items:center;
  gap:14px; margin:10px 0; font-size:0.89rem; }}
.is-mrow span {{ color:{V['ink2']}; }}
.is-mrow b {{ font-family:"Source Code Pro",monospace; font-weight:600; color:{V['ink']}; text-align:right; }}
.is-bar {{ display:block; height:7px; border-radius:4px; background:{V['grid']}; overflow:hidden; }}
.is-bar i {{ display:block; height:100%; border-radius:4px; background:{V['model']}; }}
.is-tbl tr.tot td {{ border-top:1.5px solid {V['border']}; border-bottom:none; padding-top:9px; }}
.is-cs.r {{ text-align:right; }}

/* -------------------------------------------------------------------- result summary tiles and label/value rows */
.is-metric.sm {{ padding:13px 15px 15px 15px; }}
.is-metric.sm span {{ font-size:0.64rem; letter-spacing:0.07em; margin-bottom:6px; }}
.is-metric.sm b {{ font-size:1.5rem; }}
.is-stat {{ background:{V['surface']}; border:1px solid {V['border']}; border-radius:14px; padding:15px 18px 17px 18px; height:100%; }}
.is-stat span {{ display:block; font-family:"Source Code Pro",monospace; font-size:0.7rem; font-weight:600;
  letter-spacing:0.1em; text-transform:uppercase; color:{V['muted']}; margin-bottom:9px; }}
.is-stat b {{ display:block; font-family:"Archivo",system-ui,sans-serif; font-weight:700; font-size:1.75rem; line-height:1;
  letter-spacing:-0.02em; color:{V['ink']}; }}
.is-stat b i {{ font-style:normal; font-family:"Reddit Sans",system-ui,sans-serif; font-size:1.02rem; font-weight:600;
  color:{V['brand']}; margin-left:5px; }}
.is-stat em {{ display:block; font-style:normal; font-size:0.8rem; color:{V['ink2']}; margin-top:10px; }}
.is-mrow2 {{ display:flex; justify-content:space-between; align-items:baseline; gap:10px; padding:9px 0;
  border-bottom:1px solid {V['grid']}; font-size:0.88rem; color:{V['ink2']}; }}
.is-mrow2:last-of-type {{ border-bottom:none; }}
.is-mrow2 b {{ font-family:"Source Code Pro",monospace; font-weight:600; font-size:0.95rem; color:{V['ink']}; }}

/* ------------------------------------------------------------------------------------------------ confusion matrix */
.is-cm {{ display:grid; grid-template-columns:106px 1fr 1fr; gap:8px; margin-top:14px; }}
.is-cm-h, .is-cm-s {{ font-family:"Source Code Pro",monospace; font-size:0.65rem; font-weight:600; letter-spacing:0.07em;
  text-transform:uppercase; color:{V['muted']}; }}
.is-cm-h {{ align-self:end; padding-bottom:3px; text-align:center; }}
.is-cm-s {{ display:flex; align-items:center; }}
.is-cm-c {{ border-radius:11px; padding:12px 13px 13px 13px; }}
.is-cm-c.ok {{ background:{V['soft']}; }}
.is-cm-c.no {{ background:{V['note_bg']}; }}
.is-cm-c span {{ display:block; font-family:"Source Code Pro",monospace; font-size:0.63rem; font-weight:600;
  letter-spacing:0.07em; text-transform:uppercase; color:{V['ink2']}; margin-bottom:6px; }}
.is-cm-c b {{ display:block; font-family:"Source Code Pro",monospace; font-size:1.3rem; line-height:1; color:{V['ink']}; }}
.is-cm-c em {{ display:block; font-style:normal; font-size:0.78rem; color:{V['ink2']}; margin-top:5px; }}

/* ------------------------------------------------------------------------------- per-residue explanation (SHAP) bars */
/* One colour, with the direction carried by the side of the centre line and spelled out in the header: rust means
   "what experiments say" everywhere else in this app, so it must not be reused for "lowers the score" here. */
.is-divhead {{ display:flex; justify-content:space-between; margin:18px 0 5px 214px; padding-right:76px;
  font-family:"Source Code Pro",monospace; font-size:0.65rem; font-weight:600; letter-spacing:0.08em;
  text-transform:uppercase; color:{V['muted']}; }}
.is-div {{ display:grid; grid-template-columns:200px 1fr 62px; align-items:center; gap:14px; margin:7px 0; font-size:0.87rem; }}
.is-div > span:first-child {{ color:{V['ink2']}; }}
.is-div b {{ font-family:"Source Code Pro",monospace; font-weight:600; color:{V['ink']}; text-align:right; }}
.is-dbar {{ position:relative; display:block; height:22px; border-radius:6px; background:{V['page']};
  border:1px solid {V['grid']}; }}
.is-dbar::after {{ content:""; position:absolute; left:50%; top:0; bottom:0; width:1px; background:{V['axis']}; }}
.is-dbar i {{ position:absolute; top:3px; bottom:3px; background:{V['model']}; }}
.is-dbar i.up {{ border-radius:0 5px 5px 0; }}
.is-dbar i.dn {{ border-radius:5px 0 0 5px; }}

/* --------------------------------------------------------------------------------------------------------- controls */
button, [role="tab"], [data-baseweb="select"], [role="radio"], label {{ cursor:pointer; }}
.stButton > button, .stDownloadButton > button {{ min-height:44px; border-radius:10px; font-weight:600;
  transition:transform 120ms ease, box-shadow 150ms ease; }}
.stButton > button[kind="primary"], .stDownloadButton > button[kind="primary"] {{ background:{V['brand']}; border-color:{V['brand']}; color:{V['on_brand']}; }}
.stButton > button[kind="primary"]:hover {{ transform:translateY(-1px); box-shadow:0 8px 20px -10px {V['brand']}; }}
.st-key-use_example button {{ background:transparent !important; border:none !important; box-shadow:none !important;
  color:{V['brand']} !important; padding:0 !important; min-height:30px; justify-content:flex-end !important; }}
.st-key-use_example button p {{ font-family:"Source Code Pro",monospace; font-weight:600; font-size:0.81rem; }}
.st-key-use_example button:hover p {{ text-decoration:underline; }}
.st-key-card_set [data-testid="stSliderThumbValue"] {{ display:none; }}   /* the value already sits in the box above */
.st-key-card_seq textarea {{ font-family:"Source Code Pro",monospace !important; font-size:0.86rem !important; line-height:1.7;
  letter-spacing:0.04em; background:{V['page']} !important; border-radius:11px !important; }}
button:focus-visible, [role="tab"]:focus-visible, [role="radio"]:focus-visible, textarea:focus-visible,
input:focus-visible {{ outline:3px solid {V['focus']} !important; outline-offset:2px; }}
@media (prefers-reduced-motion: reduce) {{ *, *::before, *::after {{ transition:none !important; animation:none !important; }} }}
.st-key-theme_hook {{ position:absolute; width:1px; height:1px; overflow:hidden; opacity:0; pointer-events:none; }}
</style>""", unsafe_allow_html=True)

# Theme switch -> rerun once so the Altair charts (coloured in Python) redraw. Uses Streamlit's own "R" rerun key, which keeps the
# current page, protein, threshold and pasted sequence. Does nothing if the parent page is not reachable.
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
def prob_hist(bins: int = 60) -> pd.DataFrame:
    """Binned here rather than in Vega: 88,000 residues would otherwise be shipped to the browser for a 60-bar chart."""
    p = pd.read_parquet(ROOT / "results" / "demo_test_probabilities.parquet")["prob"].to_numpy(dtype=float)
    counts, edges = np.histogram(p, bins=bins, range=(0.0, 1.0))
    return pd.DataFrame({"lo": edges[:-1], "hi": edges[1:], "residues": counts})


@st.cache_data(show_spinner=False)
def threshold_curve() -> pd.DataFrame:
    return pd.read_csv(ROOT / "results" / "demo_threshold_curve.csv")


@st.cache_data(show_spinner=False)
def family_importance() -> dict:
    return json.loads((ROOT / "results" / "demo_family_importance.json").read_text(encoding="utf-8"))


@st.cache_data(show_spinner=False)
def final_eval() -> dict:
    """The research model's held-out numbers (ESM-2 + RSA, 3-seed ensemble). Absent in a stripped checkout."""
    try:
        return json.loads((ROOT / "results" / "final_evaluation.json").read_text(encoding="utf-8"))["configs"]["F_final"]
    except Exception:
        return {}


_, META = get_model()
MET = META["test_metrics_at_threshold"]
DEFAULT_THR = float(META["threshold"])
ESM_DIM, ESM_SIZE = int(META["esm_dim"]), META["esm_size"]
MODEL_LINE = f"ESM-2 {ESM_SIZE} + XGBoost"
HELD = held_out()
UBIQUITIN = ">ubiquitin\nMQIFVKTLTGKTITLEVEPSDTIENVKAKIQDKEGIPPDQQRLIFAGKQLEDGRTLSDYNIQKESTLHLVLRLRGG"
METRIC_NAMES = {"accuracy": "Accuracy", "precision": "Precision", "recall": "Recall", "f1": "F-score",
                "mcc": "MCC", "pr_auc": "PR-AUC", "roc_auc": "ROC-AUC"}
METRIC_KEYS = ("accuracy", "precision", "recall", "f1", "mcc", "pr_auc")

ss = st.session_state
# Streamlit forgets a widget's value on any run where that widget is not drawn (the threshold slider while on Overview, say).
# Re-assigning the keys at the top of every run keeps the choices across pages. Widgets therefore get their start values here,
# never through default=/index=/value= (which would clash with values set through session state).
ss.setdefault("page", PAGES[0])
ss.setdefault("pid", "3e1z_B" if "3e1z_B" in HELD else next(iter(HELD)))
ss.setdefault("seq_text", "")
ss.setdefault("loaded", None)
ss.setdefault("thr", DEFAULT_THR)
ss.setdefault("records", [])
for _k in ("page", "pid", "seq_text", "thr"):
    ss[_k] = ss[_k]


def goto(page: str):
    ss["page"] = page


def seq_len(text: str) -> int:
    """Residues in the box, ignoring FASTA headers and whitespace."""
    return len(re.sub(r"[^A-Za-z]", "", re.sub(r"^\s*>.*$", "", text, flags=re.M)))


def unique_names(recs):
    """FASTA headers can repeat or carry characters that break HTML or file names: make them safe and unique."""
    out, seen = [], {}
    for nm, sq in recs:
        nm = re.sub(r"[^A-Za-z0-9_.\-]+", "_", nm).strip("_") or "sequence"
        seen[nm] = seen.get(nm, 0) + 1
        out.append((nm if seen[nm] == 1 else f"{nm}_{seen[nm]}", sq))
    return out


def load_pid():
    """Put the chosen held-out protein in the box. Its stored probabilities and real labels are then used as they are."""
    pid = ss.get("pid")
    ss["seq_text"] = f">{pid}\n{HELD[pid]['seq']}"
    ss["loaded"], ss["errors"] = ss["seq_text"], []


def load_example():
    ss["seq_text"], ss["loaded"], ss["errors"] = UBIQUITIN, None, []


def on_upload():
    up = ss.get("fasta_up")
    if up is not None:
        ss["seq_text"] = up.getvalue().decode("utf-8", "replace")[:200_000]
        ss["loaded"], ss["errors"] = None, []


def on_text():
    ss["errors"] = []


def held_record(pid: str) -> dict:
    d = HELD[pid]
    return {"name": pid, "seq": d["seq"], "p": d["p"], "labels": d["labels"], "kind": "benchmark"}


def on_predict():
    """Validate here, so errors land next to the box. A benchmark protein still in the box uses its stored probabilities."""
    txt = ss.get("seq_text", "")
    ss["errors"], ss["active"] = [], None
    if txt and txt == ss.get("loaded"):
        rec = held_record(ss["pid"])
        ss["records"] = [rec]
        history_add(rec, float(ss["thr"]))
        ss["page"] = RESULTS
        return
    recs = unique_names(parse_fasta(txt))
    if not recs:
        ss["errors"] = ["Paste a sequence first, or press Use example."]
        return
    if len(recs) > 5:
        ss["errors"].append(f"{len(recs)} sequences pasted; only the first 5 are scored.")
    ss["errors"] += [f"{nm}: " + "; ".join(pr) for nm, sq in recs[:5] if (pr := validate_sequence(sq))]
    ok = [(nm, sq) for nm, sq in recs[:5] if not validate_sequence(sq)]
    if not ok:
        return
    ss["pending"], ss["page"] = ok, RESULTS


def ensure_records() -> list:
    """Score anything still waiting (the slow path: a pasted sequence needs the language model), then hand back the records."""
    if ss.get("pending"):
        try:
            with st.spinner("Embedding the sequence with the protein language model..."):
                out = []
                for nm, sq in ss["pending"]:
                    r = score_pasted(sq)
                    out.append({"name": nm, "seq": sq, "p": np.asarray(r["p"], dtype=float), "labels": None,
                                "kind": "pasted", "fam": np.asarray(r["fam"]), "bias": float(r["bias"])})
            ss["records"], ss["pending"] = out, None
            for rec in out:
                history_add(rec, float(ss["thr"]))
        except Exception as exc:                                # torch or the language-model download is the usual cause
            ss["errors"], ss["pending"], ss["page"] = [f"Could not score the sequence: {exc}"], None, PREDICT
            st.rerun()
    return ss.get("records") or []


def active_record(recs: list):
    """Up to five sequences can be scored at once; this is the one being looked at."""
    names = [r["name"] for r in recs]
    if not names:
        return None
    if len(names) > 1:
        if ss.get("active") not in names:
            ss["active"] = names[0]
        pick = st.segmented_control("Sequence", names, key="active", label_visibility="collapsed") or names[0]
    else:
        pick = names[0]
    return next(r for r in recs if r["name"] == pick)


def empty_state(what: str):
    st.write("")
    with st.container(key="card_empty"):
        st.markdown(f'<div class="is-ct">Nothing to show yet</div><div class="is-cs" style="margin:7px 0 15px 0">'
                    f'{what}</div>', unsafe_allow_html=True)
        st.button("Go to PPI Prediction", type="primary", key="to_predict", on_click=goto, args=(PREDICT,))


if ss.setdefault("_preload", True):           # open with a benchmark protein in the box rather than an empty page
    ss["_preload"] = False
    load_pid()


def mrow(key: str, value: float) -> str:
    w = max(0.0, min(float(value), 1.0)) * 100
    return (f'<div class="is-mrow"><span>{METRIC_NAMES.get(key, key)}</span>'
            f'<span class="is-bar"><i style="width:{w:.1f}%"></i></span><b>{value:.3f}</b></div>')


# ------------------------------------------------------------------------------------------------------------ charts
def style(chart: alt.Chart, legend: str = "top-right") -> alt.Chart:
    return (chart.configure(background=T["surface"], font="Reddit Sans, system-ui, Segoe UI, sans-serif")
            .configure_axis(labelColor=T["ink2"], titleColor=T["ink2"], gridColor=T["grid"], domainColor=T["axis"],
                            tickColor=T["axis"], labelFontSize=11, titleFontSize=11, titleFontWeight="normal")
            .configure_view(stroke=None)
            .configure_legend(labelColor=T["ink2"], titleColor=T["ink2"], labelFontSize=11, titleFontSize=11, orient=legend,
                              direction="vertical", fillColor=T["surface"], padding=7, cornerRadius=8, strokeColor=T["grid"]))


def hist_chart(df: pd.DataFrame, thr: float) -> alt.Chart:
    """Where the model's scores actually sit: most residues score low, which is why the cut-off is far below 0.5."""
    xs = alt.X("lo:Q", title="Predicted interface probability", scale=alt.Scale(domain=[0, 1], nice=False))
    bars = alt.Chart(df).mark_bar(color=T["model"], opacity=0.9).encode(
        x=xs, x2="hi:Q", y=alt.Y("residues:Q", title="Residues"), y2=alt.datum(0),
        tooltip=[alt.Tooltip("lo:Q", title="From", format=".2f"), alt.Tooltip("hi:Q", title="To", format=".2f"),
                 alt.Tooltip("residues:Q", title="Residues", format=",")])
    rule = alt.Chart(pd.DataFrame({"x": [thr]})).mark_rule(color=T["truth"], strokeDash=[5, 4], strokeWidth=2).encode(
        x=alt.X("x:Q", scale=alt.Scale(domain=[0, 1], nice=False)),
        tooltip=[alt.Tooltip("x:Q", title="Cut-off", format=".2f")])
    return style(alt.layer(bars, rule).properties(height=230))


def profile_chart(df: pd.DataFrame, thr: float, has_labels: bool) -> alt.Chart:
    """Probability along the chain, with the cut-off as a dashed line and the real interface residues as a rust lane below."""
    x0, x1 = float(df["position"].min()) - 0.5, float(df["position"].max()) + 0.5
    ylo = -0.11 if has_labels else -0.02
    ymax = float(max(0.6, df["probability"].max() * 1.12))
    xscale, yscale = alt.Scale(domain=[x0, x1], nice=False), alt.Scale(domain=[ylo, ymax], nice=False)
    xs = alt.X("position:Q", scale=xscale, axis=alt.Axis(title="Residue index", grid=False, tickMinStep=1))
    ys = alt.Y("probability:Q", scale=yscale, axis=alt.Axis(title="Probability (p)", format=".1f",
                                                            values=[v for v in (0, 0.2, 0.4, 0.6, 0.8, 1.0) if v <= ymax]))
    tip = [alt.Tooltip("label:N", title="Residue"), alt.Tooltip("probability:Q", title="Probability", format=".2f")]
    if has_labels:
        tip.append(alt.Tooltip("known:N", title="Known interface"))
    hover = alt.selection_point(name="hover", nearest=True, on="mouseover", fields=["position"], empty=False, clear="mouseout")
    base = alt.Chart(df)
    layers = [base.mark_area(color=T["model"], opacity=0.15, clip=True).encode(x=xs, y=ys, y2=alt.datum(0)),
              base.mark_line(color=T["model"], strokeWidth=2, clip=True).encode(x=xs, y=ys),
              alt.Chart(pd.DataFrame({"y": [thr]})).mark_rule(color=T["muted"], strokeDash=[5, 4]).encode(
                  y=alt.Y("y:Q", scale=yscale), tooltip=[alt.Tooltip("y:Q", title="Cut-off", format=".2f")])]
    if len(df) <= 450:
        layers.append(base.transform_filter(alt.datum.flagged == True).mark_point(                       # noqa: E712
            filled=True, size=55, color=T["model_hi"], stroke=T["surface"], strokeWidth=1.5).encode(x=xs, y=ys))
    if has_labels:
        layers.append(base.transform_filter(alt.datum.known == True).mark_rect(color=T["truth"], clip=True).encode(   # noqa: E712
            x=alt.X("x0:Q", scale=xscale), x2="x1:Q", y=alt.Y("lo:Q", scale=yscale), y2="hi:Q",
            tooltip=[alt.Tooltip("label:N", title="Known interface residue")]).transform_calculate(lo="-0.095", hi="-0.04"))
    layers.append(base.mark_point(opacity=0, size=260).encode(x=xs, y=ys, tooltip=tip).add_params(hover))
    layers.append(base.mark_rule(color=T["muted"]).encode(x=xs, opacity=alt.condition(hover, alt.value(0.7), alt.value(0))))
    layers.append(base.transform_filter(hover).mark_point(filled=True, size=90, color=T["model"], stroke=T["surface"],
                                                          strokeWidth=2).encode(x=xs, y=ys))
    return style(alt.layer(*layers).properties(height=250))


def residue_df(seq, p, labels, thr) -> pd.DataFrame:
    df = pd.DataFrame({"position": np.arange(1, len(seq) + 1), "residue": list(seq), "probability": p})
    df["flagged"] = df["probability"] >= thr
    df["x0"], df["x1"] = df["position"] - 0.5, df["position"] + 0.5
    df["label"] = df["position"].astype(str) + " " + df["residue"]
    df["known"] = (labels == 1) if labels is not None else False
    return df


PER_ROW = 30


def tiles_html(seq, p, thr, known=None) -> str:
    """The sequence as rows of coloured tiles: darker = more likely interface, ink ring = flagged, rust underline = real site."""
    rows = []
    for s in range(0, len(seq), PER_ROW):
        cells = []
        for i in range(s, min(s + PER_ROW, len(seq))):
            bg, a, v = ramp(p[i]), seq[i], p[i]
            cls = "is-t" + (" f" if v >= thr else "") + (" k" if (known is not None and known[i]) else "")
            cells.append(f'<span class="{cls}" data-pos="{i + 1}" title="{i + 1} {a}: probability {v:.2f}" '
                         f'style="background:{bg};color:{ink_on(bg)}">{a}</span>')
        pad = "".join('<span class="is-t" style="visibility:hidden">.</span>' for _ in range(PER_ROW - len(cells)))
        rows.append(f'<div class="is-row"><small>{s + 1}</small><div>{"".join(cells)}{pad}</div>'
                    f'<small class="r">{s + len(cells)}</small></div>')
    return '<div class="is-rows">' + "".join(rows) + "</div>"


def legend_html(thr: float, has_labels: bool) -> str:
    items = [f'<span><i style="width:13px;height:13px;box-shadow:0 0 0 2px {T["ink"]};border:1.5px solid {T["surface"]};'
             f'box-sizing:border-box"></i>Flagged (p &ge; {thr:.2f})</span>']
    if has_labels:
        items.append(f'<span><i style="width:15px;height:5px;background:{T["truth"]};border-radius:2px"></i>'
                     'Known interface (experimental)</span>')
    items.append(f'<span class="is-scale">Probability (p)<u></u>0.0&nbsp;&nbsp;{PMAX / 2:.1f}&nbsp;&nbsp;{PMAX:.1f}+</span>')
    return '<div class="is-legend">' + "".join(items) + "</div>"


# -------------------------------------------------------------------------------------- held-out curves and the 3D assets
@st.cache_data(show_spinner=False)
def curve_points() -> dict:
    """ROC and precision-recall curves over every held-out residue, thinned to a few hundred points for the browser."""
    from sklearn.metrics import precision_recall_curve, roc_curve
    d = pd.read_parquet(ROOT / "results" / "demo_test_probabilities.parquet")
    y, p = d["label"].to_numpy(), d["prob"].to_numpy(dtype=float)
    fpr, tpr, _ = roc_curve(y, p)
    pr, rc, _ = precision_recall_curve(y, p)
    keep = lambda n: np.unique(np.linspace(0, n - 1, min(n, 400)).astype(int))              # noqa: E731
    i, j = keep(len(fpr)), keep(len(pr))
    return {"roc": pd.DataFrame({"fpr": fpr[i], "tpr": tpr[i]}),
            "pr": pd.DataFrame({"recall": rc[j], "precision": pr[j]}),
            "base_rate": float(y.mean())}


@st.cache_data(show_spinner=False)
def confusion_at(thr: float) -> dict:
    d = pd.read_parquet(ROOT / "results" / "demo_test_probabilities.parquet")
    y, f = d["label"].to_numpy() == 1, d["prob"].to_numpy(dtype=float) >= thr
    return {"tp": int((y & f).sum()), "fp": int((~y & f).sum()),
            "fn": int((y & ~f).sum()), "tn": int((~y & ~f).sum())}


@st.cache_data(show_spinner=False)
def structures() -> dict:
    """Crystal structures of the held-out proteins, renumbered to sequence positions. Absent in a stripped checkout."""
    import gzip
    f = ROOT / "results" / "demo_structures.json.gz"
    if not f.exists():
        return {}
    try:
        with gzip.open(f, "rt", encoding="utf-8") as fh:
            return json.load(fh)
    except Exception:
        return {}


VIEWER = components.declare_component("samyoga_viewer3d", path=str(ROOT / "app" / "viewer3d"))


@st.cache_data(show_spinner="Working out what pushed each residue's score...")
def contrib_held_out(pid: str) -> dict:
    """SHAP contributions for a held-out protein, from its cached embedding (no language model needed)."""
    ids = pd.read_parquet(ROOT / "data" / "processed" / "residues.parquet", columns=["protein_id"])["protein_id"].to_numpy()
    rows = np.flatnonzero(ids == pid)
    model, meta = get_model()
    emb = np.load(ROOT / "data" / "processed" / f"esm2_{meta['esm_size']}.npy", mmap_mode="r")[rows].astype(np.float32)
    X = features_S(HELD[pid]["seq"], emb, tuple(meta["context_halves"]))
    fam, bias = family_contributions(model, X, meta)
    return {"fam": np.asarray(fam), "bias": float(bias)}


# ------------------------------------------------------------------------------------------------------ prediction history
HIST = ROOT / "results" / "prediction_history.json"
HIST_MAX = 50


def history() -> list:
    try:
        return json.loads(HIST.read_text(encoding="utf-8"))[:HIST_MAX]
    except Exception:
        return []


def history_add(rec: dict, thr: float):
    """One compact record per run, kept on disk so the list survives a restart. Probabilities are rounded to 3 places."""
    p = np.asarray(rec["p"], dtype=float)
    flagged = p >= thr
    top = sorted(zip(p, range(1, len(p) + 1), rec["seq"]), reverse=True)[:5]
    row = {"when": pd.Timestamp.now().isoformat(timespec="seconds"), "name": rec["name"], "kind": rec["kind"],
           "length": len(rec["seq"]), "threshold": round(thr, 2), "n_flagged": int(flagged.sum()),
           "mean_flagged": round(float(p[flagged].mean()), 3) if flagged.any() else None,
           "top": [[a, int(i), round(float(v), 3)] for v, i, a in top],
           "seq": rec["seq"], "p": [round(float(v), 3) for v in p]}
    if rec.get("labels") is not None:
        lab = np.asarray(rec["labels"]) == 1
        row["known_total"], row["known_found"] = int(lab.sum()), int((lab & flagged).sum())
    rows = [r for r in history() if not (r["name"] == row["name"] and r["length"] == row["length"])]
    try:
        HIST.write_text(json.dumps([row] + rows[:HIST_MAX - 1]), encoding="utf-8")
    except Exception:
        pass                                                   # a read-only checkout should not break a prediction


def history_clear():
    try:
        HIST.unlink(missing_ok=True)
    except Exception:
        pass


@st.cache_data(show_spinner=False)
def dataset_stats() -> dict:
    """The three DeepPPISP sets behind the benchmark: proteins, residues and real interface residues in each."""
    try:
        df = pd.read_csv(ROOT / "data" / "processed" / "proteins.csv")
    except Exception:
        return {}
    g = df.groupby("dset").agg(proteins=("protein_id", "size"), residues=("length", "sum"), sites=("n_pos", "sum"))
    g["held_out"] = df[df["split"] == "test"].groupby("dset").size().reindex(g.index).fillna(0).astype(int)
    g = g.sort_values("proteins", ascending=False)
    return {"rows": [{"dset": i, **{k: int(v) for k, v in r.items()}} for i, r in g.iterrows()],
            "proteins": int(g["proteins"].sum()), "residues": int(g["residues"].sum()),
            "sites": int(g["sites"].sum()), "held_out": int(g["held_out"].sum())}


def record_contrib(rec: dict):
    """Per-residue SHAP for the record on screen: already computed for a pasted sequence, recomputed for a benchmark one."""
    if rec.get("fam") is not None:
        return {"fam": np.asarray(rec["fam"]), "bias": float(rec["bias"])}
    if rec.get("kind") == "benchmark":
        try:
            return contrib_held_out(rec["name"])
        except Exception:
            return None
    return None


def open_history():
    """Put a saved record back on the Prediction Results page, exactly as it was scored."""
    hs = history()
    i = int(ss.get("hpick") or 0)
    if not (0 <= i < len(hs)):
        return
    h = hs[i]
    if h["kind"] == "benchmark" and h["name"] in HELD:
        ss["records"] = [held_record(h["name"])]
    else:
        ss["records"] = [{"name": h["name"], "seq": h["seq"], "p": np.asarray(h["p"], dtype=float),
                          "labels": None, "kind": h["kind"]}]
    ss["active"], ss["thr"], ss["page"] = None, float(h["threshold"]), RESULTS
# ----------------------------------------------------------------------------------------------------------------- shell
with st.sidebar:
    st.button("Sam:primary[yoga]", key="logo_home", on_click=goto, args=(HOME,), width="stretch",
              help="Back to the Home Dashboard")
    with st.container(key="nav"):
        st.radio("Page", PAGES, key="page", label_visibility="collapsed",
                 format_func=lambda p: f":material/{ICONS[p]}: {p}")
    st.markdown(f'<div class="is-ready"><b><i></i>Model ready</b><span>{MODEL_LINE}</span></div>', unsafe_allow_html=True)
# Shown only when the sidebar is collapsed (CSS), so the name never leaves the screen. Still a button: it goes home.
st.button("Sam:primary[yoga]", key="logo_corner", on_click=goto, args=(HOME,), help="Back to the Home Dashboard")
page = ss["page"]


def header(eyebrow: str, title: str, sub: str = ""):
    st.markdown(f'<div class="is-eyebrow">{eyebrow}</div><h1 class="is-h1">{title}</h1>'
                + (f'<div class="is-sub">{sub}</div>' if sub else ""), unsafe_allow_html=True)


# ===================================================================================================== 1. HOME DASHBOARD
if page == HOME:
    header("Home Dashboard", "Protein interaction insights",
           "Predicting which residues of a protein sit in a protein&ndash;protein interface, from sequence alone.")
    st.write("")
    for col, (k, lab) in zip(st.columns(4, gap="medium"),
                             (("mcc", "MCC"), ("pr_auc", "PR-AUC"), ("precision", "Precision"), ("recall", "Recall"))):
        col.markdown(f'<div class="is-metric"><span>{lab}</span><b>{MET[k]:.2f}</b></div>', unsafe_allow_html=True)
    st.caption(f"Measured on {len(HELD)} whole proteins the model never saw while learning, at the default cut-off "
               f"{DEFAULT_THR:.2f}. Whole proteins are held out, not random residues.")
    st.write("")
    left, right = st.columns([2, 1], gap="medium")
    with left:
        with st.container(key="card_hist"):
            st.markdown('<div class="is-ct">Prediction probability distribution</div>'
                        '<div class="is-cs">Every residue of the held-out proteins, by the score the model gave it.</div>',
                        unsafe_allow_html=True)
            st.altair_chart(hist_chart(prob_hist(), DEFAULT_THR), use_container_width=True)
            st.markdown(f'<div class="is-cs">Most residues score low, so the useful cut-off (dashed, {DEFAULT_THR:.2f}) sits '
                        'far below 0.5. Raising it flags fewer residues and gets more of them right.</div>',
                        unsafe_allow_html=True)
    with right:
        with st.container(key="card_start"):
            st.markdown('<div class="is-ct">Start a new prediction</div>'
                        '<div class="is-cs" style="margin:7px 0 14px 0">Paste a protein sequence, or load one of the '
                        f'{len(HELD)} benchmark proteins whose real interface is known, and get a probability for every '
                        'residue.</div>', unsafe_allow_html=True)
            st.button("Start prediction", type="primary", key="start", on_click=goto, args=(PREDICT,), width="stretch")
            st.markdown(f'<div class="is-note" style="margin-top:15px">A research prototype. About '
                        f'{MET["precision"] * 100:.0f}% of flagged residues are real interface residues, and it finds about '
                        f'{MET["recall"] * 100:.0f}% of them. Not for clinical or production use.</div>',
                        unsafe_allow_html=True)
    st.write("")
    d1, d2 = st.columns([2, 1], gap="medium")
    with d1:
        with st.container(key="card_data"):
            st.markdown('<div class="is-ct">Benchmark dataset</div>'
                        '<div class="is-cs">The DeepPPISP collection this model is trained and measured on.</div>',
                        unsafe_allow_html=True)
            ds = dataset_stats()
            if ds:
                rows = "".join(
                    f'<tr><td class="is-mono">{r["dset"]}</td><td class="r">{r["proteins"]}</td>'
                    f'<td class="r">{r["residues"]:,}</td><td class="r">{r["sites"]:,}</td>'
                    f'<td class="r">{r["sites"] / r["residues"] * 100:.1f}%</td><td class="r">{r["held_out"]}</td></tr>'
                    for r in ds["rows"])
                st.markdown(
                    '<table class="is-tbl"><tr><th>Set</th><th class="r">Proteins</th><th class="r">Residues</th>'
                    '<th class="r">Interface</th><th class="r">Share</th><th class="r">Held out</th></tr>'
                    f'{rows}<tr class="tot"><td><b>All three</b></td><td class="r"><b>{ds["proteins"]}</b></td>'
                    f'<td class="r"><b>{ds["residues"]:,}</b></td><td class="r"><b>{ds["sites"]:,}</b></td>'
                    f'<td class="r"><b>{ds["sites"] / ds["residues"] * 100:.1f}%</b></td>'
                    f'<td class="r"><b>{ds["held_out"]}</b></td></tr></table>', unsafe_allow_html=True)
                st.markdown('<div class="is-strip" style="margin-top:14px">Only about one residue in seven is an interface '
                            'residue, so a model that flagged nothing would still be right 85% of the time. That is why MCC '
                            'and PR-AUC are the headline numbers here and accuracy is not.</div>', unsafe_allow_html=True)
            else:
                st.markdown('<div class="is-strip">data/processed/proteins.csv is not in this checkout, so the dataset '
                            'breakdown cannot be shown.</div>', unsafe_allow_html=True)
    with d2:
        with st.container(key="card_act"):
            st.markdown('<div class="is-ct">Prediction activity</div>', unsafe_allow_html=True)
            hs = history()
            if hs:
                last = hs[0]
                st.markdown(
                    f'<div class="is-mrow2"><span>Predictions saved</span><b>{len(hs)}</b></div>'
                    f'<div class="is-mrow2"><span>Residues scored</span><b>{sum(h["length"] for h in hs):,}</b></div>'
                    f'<div class="is-mrow2"><span>Residues flagged</span><b>{sum(h["n_flagged"] for h in hs):,}</b></div>'
                    f'<div class="is-cs" style="margin-top:13px">Most recent: <b class="is-mono">{last["name"]}</b>, '
                    f'{last["length"]} residues, {last["n_flagged"]} flagged at {last["threshold"]:.2f}.</div>',
                    unsafe_allow_html=True)
                st.button("See prediction history", key="to_hist", on_click=goto, args=(HISTORY,), width="stretch")
            else:
                st.markdown('<div class="is-cs" style="margin:7px 0 14px 0">No predictions yet. Every run you make is saved '
                            'here, so you can come back to it after a restart.</div>', unsafe_allow_html=True)

# ====================================================================================================== 2. PPI PREDICTION
elif page == PREDICT:
    header("PPI Prediction", "Predict interface residues", f"Sequence-only model &middot; {MODEL_LINE}")
    st.write("")
    left, right = st.columns([2, 1], gap="medium")
    with left:
        with st.container(key="card_seq"):
            h1, h2 = st.columns([3, 1], vertical_alignment="center")
            h1.markdown('<div class="is-ct">Protein sequence (FASTA)</div>', unsafe_allow_html=True)
            n = seq_len(ss.get("seq_text", ""))
            over = ' style="color:' + T["note_ink"] + '"' if n > MAX_LEN else ""
            h2.markdown(f'<div class="is-count"{over}>{n} / {MAX_LEN:,}</div>', unsafe_allow_html=True)
            st.text_area("Protein sequence", height=175, key="seq_text", on_change=on_text, label_visibility="collapsed",
                         placeholder=">my_protein\nMKTAYIAKQRQISFVKSHFSRQ...")
            st.markdown('<div class="is-cs">FASTA format, for example <code>&gt;protein_name</code> followed by the '
                        f'amino-acid sequence (20 to {MAX_LEN:,} residues). Up to 5 sequences at once.</div>',
                        unsafe_allow_html=True)
            st.write("")
            u1, u2 = st.columns([1.5, 1], vertical_alignment="center")
            with u1:
                with st.popover("Upload FASTA file", icon=":material/upload:", width="stretch"):
                    st.file_uploader("FASTA file", type=["fasta", "fa", "faa", "fas", "seq", "txt"], key="fasta_up",
                                     on_change=on_upload, label_visibility="collapsed")
            u2.button("Use example", key="use_example", on_click=load_example, width="stretch",
                      help="Ubiquitin: a 76-residue protein that is not in the benchmark")
            st.markdown('<div class="is-lab" style="margin-top:18px">Or load a benchmark protein</div>',
                        unsafe_allow_html=True)
            b1, b2 = st.columns([2.4, 1], vertical_alignment="bottom")
            b1.selectbox("Benchmark protein", list(HELD), key="pid", label_visibility="collapsed",
                         format_func=lambda k: f"{k}  ·  {len(HELD[k]['seq'])} residues  ·  "
                                               f"{int(HELD[k]['labels'].sum())} real sites")
            b2.button("Load", key="go_test", on_click=load_pid, width="stretch")
            st.markdown(f'<div class="is-cs" style="margin-top:7px">These {len(HELD)} proteins were held out of training, so '
                        'their real interface residues can be shown next to the prediction, and they have a crystal structure '
                        'for the Visualization page.</div>', unsafe_allow_html=True)
            for e in ss.get("errors", []):
                st.error(e)
    with right:
        with st.container(key="card_set"):
            st.markdown('<div class="is-ct">Prediction settings</div>', unsafe_allow_html=True)
            st.write("")
            t1, t2 = st.columns([2, 1], vertical_alignment="center")
            t1.markdown('<div class="is-lab" style="margin:0">Threshold</div>', unsafe_allow_html=True)
            t2.markdown(f'<div class="is-count is-mono" style="border:1px solid {T["border"]};border-radius:8px;'
                        f'padding:5px 0;color:{T["ink"]};text-align:center;font-weight:600">{ss["thr"]:.2f}</div>',
                        unsafe_allow_html=True)
            st.slider("Threshold", 0.05, 0.60, step=0.01, key="thr", label_visibility="collapsed")
            cv = threshold_curve()
            at = cv.iloc[(cv["threshold"] - ss["thr"]).abs().argmin()]
            st.markdown(f'<div class="is-cs">Residues with a predicted probability of at least <b>{ss["thr"]:.2f}</b> are '
                        'classified as interface residues.</div>'
                        f'<div class="is-strip" style="margin-top:13px">At this cut-off, across the held-out proteins, '
                        f'<b>{at["precision"] * 100:.0f}%</b> of flagged residues are real interface residues and the model '
                        f'finds <b>{at["recall"] * 100:.0f}%</b> of them.</div>', unsafe_allow_html=True)
            st.write("")
            st.button("Predict residues", type="primary", key="predict", on_click=on_predict, width="stretch",
                      icon=":material/play_arrow:")
            st.markdown('<div class="is-cs" style="margin-top:11px">A sequence the model has not seen takes about 30 seconds '
                        'the first time, while the language model loads. A benchmark protein is instant.</div>',
                        unsafe_allow_html=True)
# =================================================================================================== 3. PREDICTION RESULTS
elif page == RESULTS:
    recs = ensure_records()
    if not recs:
        header("Prediction Results", "Prediction results")
        empty_state("Run a prediction first and the per-residue probabilities, the classification and the confidence in "
                    "each call will appear here.")
    else:
        rec = active_record(recs)
        seq, p, labels = rec["seq"], rec["p"], rec["labels"]
        thr = float(ss["thr"])
        flagged = p >= thr
        n_flag = int(flagged.sum())
        has_labels = labels is not None
        df = residue_df(seq, p, labels, thr)
        hi = 2 * thr                                    # "high confidence" = twice the cut-off, stated on the page itself
        n_hi = int((p >= hi).sum())

        hl, hr = st.columns([3, 1], vertical_alignment="center")
        with hl:
            header("Prediction Results", "Prediction results")
            hits = (f'<span><span class="sep">|</span>&nbsp; found <b>{int((flagged & (labels == 1)).sum())}</b> of the '
                    f'<b>{int((labels == 1).sum())}</b> real interface residues</span>') if has_labels else ""
            st.markdown(f'<div class="is-meta"><span>Sequence: <b class="is-mono">{rec["name"]}</b></span>'
                        f'<span class="is-badge">&#10003; Completed</span>'
                        f'<span><span class="sep">|</span>&nbsp; {len(seq)} residues, cut-off {thr:.2f}</span>'
                        f'{hits}</div>', unsafe_allow_html=True)
        with hr:
            st.button("New prediction", key="back", on_click=goto, args=(PREDICT,), width="stretch",
                      icon=":material/arrow_back:")
        st.write("")

        s1, s2, s3 = st.columns(3, gap="medium")
        s1.markdown('<div class="is-stat"><span>Interaction probability</span>'
                    f'<b>{p.max():.2f}</b><em>highest of {len(seq)} residues &middot; median '
                    f'{float(np.median(p)):.2f}</em></div>', unsafe_allow_html=True)
        s2.markdown('<div class="is-stat"><span>Classification</span>'
                    f'<b>{n_flag} <i>interface</i></b><em>{len(seq) - n_flag} not interface, at p &ge; '
                    f'{thr:.2f}</em></div>', unsafe_allow_html=True)
        s3.markdown('<div class="is-stat"><span>Confidence in those calls</span>'
                    f'<b>{n_hi} <i>high</i></b><em>{n_flag - n_hi} moderate &middot; high means p &ge; {hi:.2f}</em></div>',
                    unsafe_allow_html=True)
        st.markdown('<div class="is-cs" style="margin:9px 2px 0 2px">The probability <i>is</i> the confidence: it is the '
                    'model&rsquo;s own estimate that the residue sits in an interface, so there is no second score. '
                    f'Across the held-out proteins, about {MET["precision"] * 100:.0f}% of residues flagged at the default '
                    'cut-off really are interface residues.</div>', unsafe_allow_html=True)
        st.write("")

        with st.container(key="card_map"):
            m1, m2 = st.columns([1.1, 2], vertical_alignment="center")
            m1.markdown('<div class="is-ct">Residue map</div>'
                        '<div class="is-cs">Predicted interface probability</div>', unsafe_allow_html=True)
            m2.markdown(legend_html(thr, has_labels), unsafe_allow_html=True)
            st.markdown(tiles_html(seq, p, thr, labels == 1 if has_labels else None), unsafe_allow_html=True)
            if n_flag == 0:
                st.markdown(f'<div class="is-note">Nothing reaches {thr:.2f} in this protein. Lower the threshold on the '
                            'PPI Prediction page to see the most likely residues.</div>', unsafe_allow_html=True)

        st.write("")
        c1, c2, c3 = st.columns([1.95, 1.45, 1.05], gap="medium")
        with c1:
            with st.container(key="card_prof"):
                st.markdown('<div class="is-ct">Interaction probability by residue</div>'
                            f'<div class="is-cs">The dashed line is your cut-off ({thr:.2f}).</div>', unsafe_allow_html=True)
                st.altair_chart(profile_chart(df, thr, has_labels), use_container_width=True)
        with c2:
            with st.container(key="card_hot"):
                st.markdown('<div class="is-ct">Top interface hotspots</div>'
                            '<div class="is-cs">The highest-scoring residues.</div>', unsafe_allow_html=True)
                top = df.nlargest(5, "probability")
                extra = '<th class="r">Real</th>' if has_labels else ""
                rows = "".join(
                    f'<tr><td class="is-mono">{r.residue} {r.position}</td><td class="r">{r.probability:.2f}</td>'
                    f'<td class="r">{"high" if r.probability >= hi else "moderate" if r.flagged else "&ndash;"}</td>'
                    + (f'<td class="r">{"&#10003;" if r.known else "&ndash;"}</td>' if has_labels else "")
                    + '</tr>' for r in top.itertuples())
                st.markdown(f'<table class="is-tbl"><tr><th>Residue</th><th class="r">p</th>'
                            f'<th class="r">Conf.</th>{extra}</tr>{rows}</table>', unsafe_allow_html=True)
                st.markdown('<div class="is-cs" style="margin-top:11px">Every residue at or above the cut-off is classified '
                            'as interface; the ones listed here are the model&rsquo;s strongest calls.</div>',
                            unsafe_allow_html=True)
        with c3:
            with st.container(key="card_exp"):
                st.markdown('<div class="is-ct">Export</div>', unsafe_allow_html=True)
                out = df[["position", "residue", "probability", "flagged"] + (["known"] if has_labels else [])].copy()
                out.columns = ["residue_index", "amino_acid", "probability", f"flagged_at_{thr:.2f}"] + \
                              (["known_interface"] if has_labels else [])
                st.download_button("Export results (CSV)", out.to_csv(index=False).encode(),
                                   f"{rec['name']}_interface_predictions.csv", "text/csv", type="primary", width="stretch",
                                   icon=":material/download:", key="dl")
                st.markdown('<div class="is-cs" style="margin-top:12px">The file holds every residue:</div>'
                            '<ul class="is-bul"><li>Residue index</li><li>Amino acid</li><li>Probability</li>'
                            f'<li>Classification (p &ge; {thr:.2f})</li>'
                            + ('<li>Known interface (experimental)</li>' if has_labels else '') + '</ul>'
                            f'<div class="is-note" style="margin-top:12px">Research prototype: about '
                            f'{MET["precision"] * 100:.0f}% of flagged residues are real. Not for clinical or production use.'
                            '</div>', unsafe_allow_html=True)

# ======================================================================================================= 4. VISUALIZATION
elif page == VISUAL:
    recs = ss.get("records") or []
    if not recs:
        header("Visualization", "Protein interaction visualization")
        empty_state("Run a prediction first. A benchmark protein is then drawn in 3D with the predicted interface on its "
                    "surface; a pasted sequence has no structure, so it is drawn along the chain instead.")
    else:
        rec = active_record(recs)
        seq, p, labels = rec["seq"], rec["p"], rec["labels"]
        thr = float(ss["thr"])
        has_labels = labels is not None
        st_all = structures()
        entry = st_all.get(rec["name"]) if rec.get("kind") == "benchmark" else None
        header("Visualization", "Protein interaction visualization",
               f"<b class='is-mono'>{rec['name']}</b> &middot; {len(seq)} residues &middot; cut-off {thr:.2f}")
        st.write("")
        if entry:
            with st.container(key="card_3d"):
                v1, v2 = st.columns([1.4, 1], vertical_alignment="center")
                v1.markdown('<div class="is-ct">Predicted interface on the structure</div>'
                            f'<div class="is-cs">Crystal structure <b class="is-mono">{entry["pdb_id"].upper()}</b>, chain '
                            f'{entry["chains"]} &middot; {entry["mapped"]} of {len(seq)} residues have coordinates.</div>',
                            unsafe_allow_html=True)
                v2.markdown('<div class="is-cs r">Deeper teal means a higher probability; sticks mark the residues above '
                            'the cut-off. <b>Real interface</b> and <b>Both</b> compare the prediction with the experiment. '
                            'Hovering a residue tile below lights it up in the structure.</div>', unsafe_allow_html=True)
                sel = ss.get("sel_pos") if isinstance(ss.get("sel_pos"), int) else None
                hit = VIEWER(pid=rec["name"], name=rec["name"], pdb=entry["pdb"], seq=seq,
                             probs=[float(v) for v in p], cols=[ramp(float(v)) for v in p],
                             known=[bool(k) for k in (labels == 1)] if has_labels else None,
                             thr=thr, sel=sel, click=True, height=460,
                             colors={"surface": T["surface"], "ink": T["ink"], "on_brand": T["on_brand"],
                                     "border": T["border"], "brand": T["brand"], "chip": T["soft"], "focus": T["focus"],
                                     "truth": T["truth"], "neutral": T["axis"], "ramp_lo": T["ramp"][0],
                                     "ramp_hi": T["ramp"][1], "query": T["model"], "add": T["accent"],
                                     "remove": T["note_ink"]},
                             key="v3d", default=None)
                if isinstance(hit, dict) and hit.get("pos") and hit.get("n") != ss.get("_hit"):
                    ss["_hit"], ss["sel_pos"] = hit.get("n"), int(hit["pos"])
                    st.rerun()
                if sel and 1 <= sel <= len(seq):
                    st.markdown(f'<div class="is-strip">Residue <b class="is-mono">{seq[sel - 1]} {sel}</b> &middot; '
                                f'probability <b>{float(p[sel - 1]):.2f}</b> &middot; '
                                f'{"classified as interface" if p[sel - 1] >= thr else "not classified as interface"}'
                                + (f' &middot; {"a real interface residue" if labels[sel - 1] == 1 else "not a real interface residue"}'
                                   if has_labels else "") + '</div>', unsafe_allow_html=True)
                    st.button("Explain this residue", key="to_shap", on_click=goto, args=(SHAP,),
                              icon=":material/lightbulb:")
        else:
            with st.container(key="card_no3d"):
                why = ("This sequence was pasted, so there is no experimental structure to draw it on."
                       if rec.get("kind") != "benchmark" else
                       "results/demo_structures.json.gz is not in this checkout, so the structure cannot be drawn.")
                st.markdown(f'<div class="is-ct">No 3D structure for this protein</div><div class="is-cs">{why} Predicting '
                            'a structure is a separate problem from predicting an interface, so the interaction is shown '
                            'along the chain instead &mdash; the prediction itself is unaffected.</div>',
                            unsafe_allow_html=True)
                st.altair_chart(profile_chart(residue_df(seq, p, labels, thr), thr, has_labels), use_container_width=True)

        st.write("")
        with st.container(key="card_map2"):
            m1, m2 = st.columns([1.1, 2], vertical_alignment="center")
            m1.markdown('<div class="is-ct">Residue map</div>'
                        '<div class="is-cs">Predicted interface probability</div>', unsafe_allow_html=True)
            m2.markdown(legend_html(thr, has_labels), unsafe_allow_html=True)
            st.markdown(tiles_html(seq, p, thr, labels == 1 if has_labels else None), unsafe_allow_html=True)

# ===================================================================================================== 5. MODEL PERFORMANCE
elif page == PERF:
    thr = float(ss["thr"])
    header("Model Performance", "Held-out performance",
           f"{len(HELD)} whole proteins the model never saw while learning. Whole proteins are held out, not random "
           "residues.")
    st.write("")
    tiles = (("accuracy", "Accuracy"), ("precision", "Precision"), ("recall", "Recall"),
             ("f1", "F1-score"), ("mcc", "MCC"), ("roc_auc", "ROC-AUC"))
    for col, (k, lab) in zip(st.columns(6, gap="small"), tiles):
        col.markdown(f'<div class="is-metric sm"><span>{lab}</span><b>{MET[k]:.3f}</b></div>', unsafe_allow_html=True)
    st.caption(f"At the default cut-off {DEFAULT_THR:.2f}. Accuracy is the weakest of these: only about 15% of residues are "
               "interface residues, so flagging nothing already scores about 0.85.")
    st.write("")
    cur = curve_points()
    r1, r2 = st.columns(2, gap="medium")
    with r1:
        with st.container(key="card_roc"):
            st.markdown('<div class="is-ct">ROC curve</div>'
                        f'<div class="is-cs">Area under the curve {MET["roc_auc"]:.3f}. The dashed diagonal is chance.</div>',
                        unsafe_allow_html=True)
            diag = alt.Chart(pd.DataFrame({"x": [0, 1], "y": [0, 1]})).mark_line(
                color=T["zero"], strokeDash=[5, 4], strokeWidth=1.5).encode(x="x:Q", y="y:Q")
            roc = alt.Chart(cur["roc"]).mark_line(color=T["model"], strokeWidth=2.5).encode(
                x=alt.X("fpr:Q", title="False positive rate", scale=alt.Scale(domain=[0, 1], nice=False)),
                y=alt.Y("tpr:Q", title="True positive rate (recall)", scale=alt.Scale(domain=[0, 1], nice=False)),
                tooltip=[alt.Tooltip("fpr:Q", title="False positive rate", format=".3f"),
                         alt.Tooltip("tpr:Q", title="Recall", format=".3f")])
            st.altair_chart(style(alt.layer(diag, roc).properties(height=250)), use_container_width=True)
    with r2:
        with st.container(key="card_pr"):
            st.markdown('<div class="is-ct">Precision&ndash;recall curve</div>'
                        f'<div class="is-cs">Area under the curve {MET["pr_auc"]:.3f}. The dashed line is what guessing at '
                        f'the base rate ({cur["base_rate"]:.3f}) would give.</div>', unsafe_allow_html=True)
            base = alt.Chart(pd.DataFrame({"y": [cur["base_rate"]]})).mark_rule(
                color=T["zero"], strokeDash=[5, 4], strokeWidth=1.5).encode(y="y:Q")
            prc = alt.Chart(cur["pr"]).mark_line(color=T["model"], strokeWidth=2.5).encode(
                x=alt.X("recall:Q", title="Recall", scale=alt.Scale(domain=[0, 1], nice=False)),
                y=alt.Y("precision:Q", title="Precision", scale=alt.Scale(domain=[0, 1], nice=False)),
                tooltip=[alt.Tooltip("recall:Q", format=".3f"), alt.Tooltip("precision:Q", format=".3f")])
            st.altair_chart(style(alt.layer(base, prc).properties(height=250)), use_container_width=True)
    st.write("")
    r3, r4, r5 = st.columns([1.12, 1.3, 1], gap="medium")
    with r3:
        with st.container(key="card_conf"):
            cm = confusion_at(thr)
            tot = sum(cm.values())
            st.markdown('<div class="is-ct">Confusion matrix</div>'
                        f'<div class="is-cs">Every residue of the {len(HELD)} held-out proteins, at your cut-off '
                        f'{thr:.2f}.</div>', unsafe_allow_html=True)
            cell = (lambda lab, k, good: f'<div class="is-cm-c {"ok" if good else "no"}"><span>{lab}</span>'
                                         f'<b>{cm[k]:,}</b><em>{cm[k] / tot * 100:.1f}%</em></div>')
            st.markdown('<div class="is-cm">'
                        '<div class="is-cm-h"></div><div class="is-cm-h">Predicted interface</div>'
                        '<div class="is-cm-h">Predicted not</div>'
                        '<div class="is-cm-s">Really interface</div>'
                        + cell("True positive", "tp", True) + cell("False negative", "fn", False)
                        + '<div class="is-cm-s">Really not</div>'
                        + cell("False positive", "fp", False) + cell("True negative", "tn", True)
                        + '</div>', unsafe_allow_html=True)
            st.markdown(f'<div class="is-strip" style="margin-top:14px">Of the {cm["tp"] + cm["fp"]:,} residues flagged at '
                        f'this cut-off, {cm["tp"]:,} really are interface residues. The {cm["fn"]:,} missed ones are the '
                        'cost of keeping the false positives down.</div>', unsafe_allow_html=True)
    with r4:
        with st.container(key="card_curve"):
            st.markdown('<div class="is-ct">Precision against recall, by cut-off</div>'
                        '<div class="is-cs">What the cut-off buys you. The dashed line is the default.</div>',
                        unsafe_allow_html=True)
            # Two series only: a third line would need a third hue, and a grey one fails the colour-vision check against
            # the rust. MCC gets its own single-colour chart below instead.
            cv = threshold_curve()
            long = cv.melt("threshold", ["precision", "recall"], var_name="metric", value_name="value")
            long["metric"] = long["metric"].map({"precision": "Precision (flags that are right)",
                                                 "recall": "Recall (real sites found)"})
            names = ["Precision (flags that are right)", "Recall (real sites found)"]
            line = alt.Chart(long).mark_line(strokeWidth=2.5).encode(
                x=alt.X("threshold:Q", title="Cut-off", scale=alt.Scale(nice=False)),
                y=alt.Y("value:Q", title="Score", scale=alt.Scale(domain=[0, 1], nice=False)),
                color=alt.Color("metric:N", title=None, scale=alt.Scale(domain=names, range=[T["model"], T["truth"]])),
                strokeDash=alt.StrokeDash("metric:N", title=None, scale=alt.Scale(domain=names, range=[[1, 0], [6, 3]])),
                tooltip=[alt.Tooltip("metric:N", title="Metric"), alt.Tooltip("threshold:Q", format=".2f"),
                         alt.Tooltip("value:Q", format=".3f")])
            rule = alt.Chart(pd.DataFrame({"x": [DEFAULT_THR]})).mark_rule(color=T["muted"], strokeDash=[4, 4]).encode(
                x="x:Q", tooltip=[alt.Tooltip("x:Q", title="Default cut-off", format=".2f")])
            st.altair_chart(style(alt.layer(line, rule).properties(height=280), legend="bottom"),
                            use_container_width=True)
    with r5:
        with st.container(key="card_mcc"):
            st.markdown('<div class="is-ct">MCC by cut-off</div>'
                        '<div class="is-cs">Flat across a wide band, so the exact cut-off matters less than it looks.</div>',
                        unsafe_allow_html=True)
            cv = threshold_curve()
            area = alt.Chart(cv).mark_area(color=T["model"], opacity=0.16,
                                           line={"color": T["model"], "strokeWidth": 2.5}).encode(
                x=alt.X("threshold:Q", title="Cut-off", scale=alt.Scale(nice=False)),
                y=alt.Y("mcc:Q", title="MCC", scale=alt.Scale(domain=[0, 0.32], nice=False)),
                tooltip=[alt.Tooltip("threshold:Q", format=".2f"), alt.Tooltip("mcc:Q", format=".3f")])
            rule = alt.Chart(pd.DataFrame({"x": [DEFAULT_THR]})).mark_rule(color=T["muted"], strokeDash=[4, 4]).encode(
                x="x:Q", tooltip=[alt.Tooltip("x:Q", title="Default cut-off", format=".2f")])
            st.altair_chart(style(alt.layer(area, rule).properties(height=250)), use_container_width=True)
    st.write("")
    with st.container(key="card_bench"):
        fin = final_eval()
        st.markdown('<div class="is-ct">This demo against the research model</div>'
                    '<div class="is-cs">Same held-out proteins, same protocol.</div>', unsafe_allow_html=True)
        st.write("")
        b1, b2 = st.columns(2, gap="large")
        with b1:
            st.markdown(f'<div class="is-lab">This demo &middot; sequence only &middot; {META["n_features"]} features</div>'
                        + "".join(mrow(k, float(MET[k])) for k in METRIC_KEYS), unsafe_allow_html=True)
        with b2:
            e = fin.get("ensemble", {})
            if e:
                st.markdown(f'<div class="is-lab">Research model &middot; + RSA &middot; {fin["n_features"]} features</div>'
                            + "".join(mrow(k, float(e[k])) for k in METRIC_KEYS), unsafe_allow_html=True)
            else:
                st.markdown('<div class="is-lab">Research model &middot; + RSA</div>'
                            '<div class="is-strip">results/final_evaluation.json is not in this checkout.</div>',
                            unsafe_allow_html=True)
        st.markdown('<div class="is-strip" style="margin-top:16px">The reference study reports accuracy 0.831 and MCC '
                    '0.305, but on a <b>random residue split</b>, where residues of the same protein sit on both sides. '
                    "This project's own leakage test puts that inflation at about +0.14 MCC, so those numbers are not "
                    'comparable with the ones above.</div>', unsafe_allow_html=True)

# ================================================================================================== 6. SHAP EXPLAINABILITY
elif page == SHAP:
    fam = family_importance()
    header("SHAP Explainability", "What the model leans on",
           "Exact SHAP contributions, from the trees themselves &mdash; no sampling, no surrogate model.")
    st.write("")
    left, right = st.columns([2, 1], gap="medium")
    with left:
        with st.container(key="card_fam"):
            st.markdown('<div class="is-ct">Feature families, across every held-out residue</div>'
                        f'<div class="is-cs">Share of the model&rsquo;s decision each family carries, averaged over '
                        f'{fam["n_residues"]:,} residues.</div>', unsafe_allow_html=True)
            st.write("")
            top = max(fam["share"])
            st.markdown("".join(
                f'<div class="is-mrow"><span>{nm}</span><span class="is-bar">'
                f'<i style="width:{sh / top * 100:.1f}%"></i></span><b>{sh * 100:.0f}%</b></div>'
                for nm, sh in zip(fam["families"], fam["share"])), unsafe_allow_html=True)
            st.markdown('<div class="is-strip" style="margin-top:14px">The protein language model carries most of the '
                        'signal. The simple sequence features (composition, chain length, position) add the rest.</div>',
                        unsafe_allow_html=True)
    with right:
        with st.container(key="card_meth"):
            st.markdown('<div class="is-ct">How a score is made</div>', unsafe_allow_html=True)
            st.markdown(
                f'<div class="is-cs" style="line-height:1.85;margin-top:9px">'
                f'<b>1.</b> Read the sequence (20&ndash;{MAX_LEN:,} standard amino acids).<br>'
                f'<b>2.</b> ESM-2 {ESM_SIZE} turns every residue into {ESM_DIM} numbers.<br>'
                f'<b>3.</b> Add composition, chain length and position &mdash; {META["n_features"]} features in all.<br>'
                f'<b>4.</b> XGBoost scores each residue, stopped at round {META["best_iteration"]}.<br>'
                f'<b>5.</b> Residues above the cut-off are classified as interface.</div>'
                '<div class="is-strip" style="margin-top:14px">The research model in this project also uses <b>relative '
                'solvent accessibility</b> from a 3D structure, which lifts MCC from 0.27 to 0.37. A pasted sequence has no '
                'structure, so this demo cannot use it.</div>', unsafe_allow_html=True)
    st.write("")
    recs = ss.get("records") or []
    if not recs:
        empty_state("Run a prediction and this page also explains a single residue of it: how much each feature family "
                    "pushed that residue's score up or down.")
    else:
        rec = active_record(recs)
        seq, p = rec["seq"], rec["p"]
        thr = float(ss["thr"])
        con = record_contrib(rec)
        with st.container(key="card_why"):
            w1, w2 = st.columns([1.6, 1], vertical_alignment="bottom")
            w1.markdown('<div class="is-ct">Why this residue got its score</div>'
                        f'<div class="is-cs">One residue of <b class="is-mono">{rec["name"]}</b>, in log-odds. Every bar is '
                        'an exact contribution: the bars and the starting point add up to the score.</div>',
                        unsafe_allow_html=True)
            order = list(np.argsort(-p)[:40])
            if isinstance(ss.get("sel_pos"), int) and 1 <= ss["sel_pos"] <= len(seq) and ss["sel_pos"] - 1 not in order:
                order = [ss["sel_pos"] - 1] + order
            opts = [int(i) + 1 for i in order]
            if ss.get("sel_pos") not in opts:
                ss["sel_pos"] = opts[0]
            w2.selectbox("Residue", opts, key="sel_pos", format_func=lambda q: f"{seq[q - 1]} {q}  ·  p {p[q - 1]:.2f}")
            q = int(ss["sel_pos"])
            if con is None:
                st.markdown('<div class="is-strip">The per-residue explanation needs the cached embeddings '
                            '(data/processed), which are not in this checkout. The family shares above still apply.</div>',
                            unsafe_allow_html=True)
            else:
                vals = np.asarray(con["fam"])[q - 1]
                names = families(META)
                width = max(abs(float(v)) for v in vals) or 1.0
                bars = "".join(
                    f'<div class="is-div"><span>{nm}</span>'
                    f'<span class="is-dbar"><i class="{"up" if v >= 0 else "dn"}" '
                    f'style="width:{abs(v) / width * 50:.1f}%;{"left" if v >= 0 else "right"}:50%"></i></span>'
                    f'<b>{v:+.2f}</b></div>'
                    for nm, v in zip(names, (float(x) for x in vals)))
                st.markdown(f'<div class="is-divhead"><span>lowers the score</span><span>raises the score</span></div>'
                            f'{bars}', unsafe_allow_html=True)
                tot = float(con["bias"]) + float(vals.sum())
                st.markdown(
                    f'<div class="is-strip" style="margin-top:15px">Starting point for every residue '
                    f'<b>{con["bias"]:+.2f}</b>, plus these contributions <b>{vals.sum():+.2f}</b>, gives '
                    f'<b>{tot:+.2f}</b> in log-odds &mdash; a probability of <b>{1 / (1 + np.exp(-tot)):.2f}</b>, which is '
                    f'{"at or above" if p[q - 1] >= thr else "below"} your cut-off of {thr:.2f}.</div>',
                    unsafe_allow_html=True)
                st.markdown('<div class="is-cs" style="margin-top:10px">The embedding family bundles all '
                            f'{ESM_DIM} language-model numbers for this residue, which is why it dominates: it is 640 '
                            'features against 22.</div>', unsafe_allow_html=True)

# ==================================================================================================== 7. PREDICTION HISTORY
else:
    hs = history()
    header("Prediction History", "Previous prediction records",
           f"Saved to <span class='is-mono'>results/prediction_history.json</span>, so the list survives a restart. "
           f"The last {HIST_MAX} runs are kept.")
    st.write("")
    if not hs:
        empty_state("No predictions saved yet. Every run you make is recorded here with its sequence, cut-off and results.")
    else:
        with st.container(key="card_hist"):
            st.markdown('<div class="is-ct">Saved predictions</div>'
                        f'<div class="is-cs">{len(hs)} record{"s" if len(hs) != 1 else ""}, newest first.</div>',
                        unsafe_allow_html=True)
            rows = []
            for h in hs:
                when = pd.Timestamp(h["when"]).strftime("%d %b, %H:%M")
                found = f'{h["known_found"]} of {h["known_total"]}' if h.get("known_total") is not None else "&ndash;"
                mean = f'{h["mean_flagged"]:.2f}' if h["mean_flagged"] is not None else "&ndash;"
                kind = "benchmark" if h["kind"] == "benchmark" else "pasted"
                rows.append(f'<tr><td>{when}</td><td class="is-mono">{h["name"]}</td><td>{kind}</td>'
                            f'<td class="r">{h["length"]}</td><td class="r">{h["threshold"]:.2f}</td>'
                            f'<td class="r">{h["n_flagged"]}</td><td class="r">{mean}</td>'
                            f'<td class="r">{found}</td></tr>')
            st.markdown('<table class="is-tbl"><tr><th>When</th><th>Sequence</th><th>Source</th><th class="r">Residues</th>'
                        '<th class="r">Cut-off</th><th class="r">Flagged</th><th class="r">Mean p</th>'
                        '<th class="r">Real sites found</th></tr>' + "".join(rows) + '</table>', unsafe_allow_html=True)
        st.write("")
        g1, g2 = st.columns([2, 1], gap="medium")
        with g1:
            with st.container(key="card_reload"):
                st.markdown('<div class="is-ct">Open a saved prediction</div>'
                            '<div class="is-cs">Its probabilities are reloaded as they were, so nothing is recomputed.</div>',
                            unsafe_allow_html=True)
                st.write("")
                o1, o2 = st.columns([2.4, 1], vertical_alignment="bottom")
                labs = [f'{h["name"]}  ·  {pd.Timestamp(h["when"]).strftime("%d %b, %H:%M")}' for h in hs]
                o1.selectbox("Saved prediction", range(len(hs)), key="hpick", label_visibility="collapsed",
                             format_func=lambda i: labs[i])
                o2.button("Open", key="hopen", on_click=open_history, width="stretch")
        with g2:
            with st.container(key="card_clear"):
                st.markdown('<div class="is-ct">Clear the history</div>'
                            '<div class="is-cs" style="margin:7px 0 13px 0">Deletes every saved record. The predictions '
                            'themselves can be run again; the file cannot be recovered.</div>', unsafe_allow_html=True)
                with st.popover("Clear history", icon=":material/delete:", width="stretch"):
                    st.markdown(f'<div class="is-cs">Delete all {len(hs)} records?</div>', unsafe_allow_html=True)
                    st.button("Yes, delete them", key="hclear", on_click=history_clear, type="primary")
