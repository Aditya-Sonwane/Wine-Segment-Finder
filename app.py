"""Wine Segment Finder: enter a wine's lab measurements, get its style segment.

Run:  streamlit run app.py
"""
import json

import joblib
import pandas as pd
import streamlit as st

from src.config import FEATURES, GROUPS, METRICS_PATH, MODEL_PATH, decimals

st.set_page_config(page_title="Wine Segment Finder", page_icon="🍷", layout="wide",
                   initial_sidebar_state="collapsed")

SEGMENT_COLORS = ["#b7791f", "#2f7d6d", "#8b1e3f", "#5b3a8c", "#2b6cb0", "#9c4221", "#4a5568", "#2f855a"]
# Hard limits for the input boxes (wider than anything seen in the data, but physically sensible)
SPECIAL_BOUNDS = {"pH": (2.0, 5.0), "density": (0.95, 1.1), "alcohol": (5.0, 20.0)}

st.markdown("""
<style>
#MainMenu, footer {visibility: hidden;}
.block-container {max-width: 1060px; padding-top: 2.2rem; padding-bottom: 3rem;}
.hero h1 {font-size: 2.3rem; margin: 0 0 .2rem 0; letter-spacing: -.5px;}
.hero p {color: #6b5d63; font-size: 1.05rem; margin: 0 0 1.2rem 0;}
.group-title {font-weight: 700; font-size: 1.02rem; margin-bottom: .1rem;}
.stNumberInput label p {font-size: .88rem;}
.st-key-form_card [class*="st-key-FormSubmitter"], .st-key-form_card [class*="st-key-FormSubmitter"] > div,
.st-key-form_card [data-testid="stFormSubmitButton"] {width: 100% !important;}
.st-key-form_card [data-testid="stFormSubmitButton"] button {width: 100%; padding: .65rem 1rem;}
.st-key-form_card [data-testid="stFormSubmitButton"] button p {font-size: 1.05rem; font-weight: 700;}
.result {border-radius: 18px; padding: 1.8rem 2rem; color: #fff; margin: 1.2rem 0 1rem 0;}
.result .eyebrow {opacity: .85; font-size: .82rem; letter-spacing: 1.2px; text-transform: uppercase;}
.result .title {font-size: 2.2rem; font-weight: 800; line-height: 1.15; margin: .25rem 0 .5rem 0;}
.result .desc {font-size: 1.05rem; opacity: .95; margin-bottom: 1rem;}
.pill {display: inline-block; padding: .25rem .8rem; border-radius: 999px; background: rgba(255,255,255,.22);
       font-weight: 700; font-size: .88rem;}
</style>
""", unsafe_allow_html=True)


def html(markup: str) -> None:
    """Render HTML. Whitespace is stripped so Markdown never mistakes indented lines for code."""
    st.markdown("".join(line.strip() for line in markup.splitlines()), unsafe_allow_html=True)


# ------------------------------------------------------------------ model
@st.cache_resource(show_spinner="Preparing the model for first use (about a minute)…")
def load_artifacts():
    try:
        if not (MODEL_PATH.exists() and METRICS_PATH.exists()):
            raise FileNotFoundError
        return joblib.load(MODEL_PATH), json.loads(METRICS_PATH.read_text())
    except Exception:                      # missing or built with another scikit-learn version
        import train
        train.main()
        return joblib.load(MODEL_PATH), json.loads(METRICS_PATH.read_text())


model, metrics = load_artifacts()
FEATS = metrics["features"]
STATS = metrics["feature_stats"]
SEGMENTS = metrics["segments"]


def seg_title(s):
    kind = {"Red-style": "Red wine", "White-style": "White wine"}.get(s["style"], "Red & white wine")
    return f"{kind} · {s['traits'][0].capitalize()}" if s["traits"] else kind


def seg_traits(s):
    return ", ".join(s["traits"]) if s["traits"] else "close to the average wine on every measurement"


def bounds(f):
    if f in SPECIAL_BOUNDS:
        return SPECIAL_BOUNDS[f]
    return 0.0, round(STATS[f]["max"] * 1.5, decimals(FEATURES[f][2]))


# ------------------------------------------------------------------ page
html("""<div class="hero"><h1>🍷 Wine Segment Finder</h1>
<p>Enter your wine's lab measurements and find out which style group it belongs to.</p></div>""")

with st.container(key="form_card"):
    with st.form("wine_form", border=True):
        cols = st.columns(3, gap="large")
        for col, group in zip(cols, GROUPS):
            with col:
                html(f'<div class="group-title">{group}</div>')
                for f in FEATS:
                    label, unit, step, grp, tip, _ = FEATURES[f]
                    if grp != group:
                        continue
                    lo, hi = bounds(f)
                    st.number_input(f"{label} ({unit})" if unit else label, min_value=lo, max_value=hi,
                                    value=float(round(STATS[f]["median"], decimals(step))), step=step,
                                    format=f"%.{decimals(step)}f", key=f"in_{f}", help=tip)
        submitted = st.form_submit_button("Find my wine's segment", type="primary")

if submitted:
    values = {f: float(st.session_state[f"in_{f}"]) for f in FEATS}
    if values["free_sulfur_dioxide"] > values["total_sulfur_dioxide"]:
        st.error("Free SO₂ cannot be higher than total SO₂ (total = free + bound). "
                 "Please correct one of the two values.")
        st.stop()

    outside = [FEATURES[f][0] for f in FEATS if not STATS[f]["min"] <= values[f] <= STATS[f]["max"]]
    res = model.explain(pd.DataFrame([values]))
    seg = SEGMENTS[res["segment"]]
    color = SEGMENT_COLORS[seg["id"] % len(SEGMENT_COLORS)]

    if outside or res["unusual"]:
        detail = (f"These values are unusual for a wine: {', '.join(outside)}. "
                  if outside else "This combination of values is unusual for a wine. ")
        st.warning(detail + "The result may be less reliable.", icon="⚠️")

    note = {"Strong": "Clear match", "Good": "Good match",
            "Borderline": "Borderline: this wine sits between two styles"}[res["match_strength"]]
    html(f"""<div class="result" style="background: linear-gradient(135deg, {color}, {color}cc);">
      <div class="eyebrow">Your wine belongs to</div>
      <div class="title">{seg_title(seg)}</div>
      <div class="desc">Typical traits: {seg_traits(seg)}</div>
      <span class="pill">{note}</span></div>""")
