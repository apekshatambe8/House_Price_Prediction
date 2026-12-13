"""
HOMELY - Discover Your Home's Value.

A Streamlit web app that estimates a house price with your trained
scikit-learn model (model.pickle). The model is only loaded and used here;
it is never retrained or modified.

Run locally:    streamlit run app.py
Run on Render:  see the start command at the bottom of this docstring.

Render settings
    Build command : pip install -r requirements.txt
    Start command : streamlit run app.py --server.port $PORT --server.address 0.0.0.0 --server.headless true --theme.base light --theme.primaryColor "#CB7087" --theme.backgroundColor "#FFF1E4" --theme.secondaryBackgroundColor "#EDBECA" --theme.textColor "#713D50"
    Environment   : PYTHON_VERSION = 3.12.8
"""
from __future__ import annotations

import html
import logging
import math
import os
import pickle
import pickletools
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

# =========================================================================== #
#  EDIT HERE  (optional)
#  The model file stores only numbers, not the currency or measurement units,
#  so none are shown by default. Fill these in if you know them.
# =========================================================================== #
CURRENCY = ""            # for example "$" or "Rs. "; leave empty to show a plain number
UNIT_HINTS: dict[str, str] = {
    # "Square_Footage": "sq ft",
    # "Lot_Size": "acres",
}

APP_NAME = "HOMELY"
TAGLINE = "Discover Your Home's Value."
BASE_DIR = Path(__file__).resolve().parent
MODEL_CANDIDATES = [os.environ.get("MODEL_PATH"), BASE_DIR / "model.pickle", BASE_DIR / "model_1.pickle"]

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("homely")

# Palette
ROSE, PINK, BLUSH, CREAM, PLUM = "#CB7087", "#EDBECA", "#FFD6DC", "#FFF1E4", "#713D50"

# Form fields the app knows how to present. The model decides which features
# are used and in which order; anything unknown here gets a plain number box.
# Limits are generic sanity checks, not statements about the training data.
FIELDS: dict[str, dict] = {
    "Square_Footage": dict(label="Square Footage", kind="int", lo=1, hi=100_000, step=50, default=1800,
                           help="Total living area of the house."),
    "Num_Bedrooms": dict(label="Bedrooms", kind="int", lo=0, hi=50, step=1, default=3,
                         help="Number of bedrooms."),
    "Num_Bathrooms": dict(label="Bathrooms", kind="int", lo=0, hi=50, step=1, default=2,
                          help="Number of bathrooms."),
    "Year_Built": dict(label="Year Built", kind="int", lo=1800, hi=2100, step=1, default=2000,
                       help="The year the house was built."),
    "Lot_Size": dict(label="Lot Size", kind="float", lo=0.0, hi=100_000.0, step=0.1, default=1.0,
                     help="Size of the plot. Use the same unit as your training dataset."),
    "Garage_Size": dict(label="Garage Size", kind="int", lo=0, hi=50, step=1, default=1,
                        help="Garage size as recorded in your training dataset."),
    "Neighborhood_Quality": dict(label="Neighborhood Quality", kind="int", lo=0, hi=100, step=1, default=5,
                                 help="Neighbourhood quality score, on the same scale as your training dataset."),
}
DEFAULT_FEATURES = list(FIELDS)


def field_spec(name: str) -> dict:
    """Presentation settings for a feature; generic numeric input if unknown."""
    if name in FIELDS:
        return FIELDS[name]
    return dict(label=name.replace("_", " "), kind="float", lo=-1e9, hi=1e9, step=1.0, default=0.0,
                help="Numeric input required by the model.")


# =========================================================================== #
#  MODEL
# =========================================================================== #
def saved_sklearn_version(path: Path) -> str | None:
    """Read the scikit-learn version recorded in the pickle without executing it."""
    try:
        strings = [a for _, a, _ in pickletools.genops(path.read_bytes()) if isinstance(a, str)]
        i = strings.index("_sklearn_version")
        return strings[i + 1]
    except Exception:
        return None


@st.cache_resource(show_spinner=False)
def load_model():
    """Load model.pickle once. Returns (model, features, path, saved_version, error)."""
    path = next((Path(c) for c in MODEL_CANDIDATES if c and Path(c).is_file()), None)
    if path is None:
        return None, [], None, None, "model.pickle was not found next to app.py."
    try:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            with open(path, "rb") as fh:
                model = pickle.load(fh)
        for w in caught:
            if "version" in str(w.message).lower():
                log.warning("Model load warning: %s", str(w.message).splitlines()[0])
    except Exception as exc:  # corrupt file, missing packages, version problems
        log.exception("Failed to load model")
        return None, [], path, None, f"{path.name} could not be loaded ({type(exc).__name__}: {exc})"

    if not hasattr(model, "predict"):
        return None, [], path, None, f"{path.name} does not contain a model that can predict."

    names = getattr(model, "feature_names_in_", None)
    if names is not None:
        features = [str(n) for n in names]
    elif getattr(model, "n_features_in_", None) == len(DEFAULT_FEATURES):
        features = list(DEFAULT_FEATURES)  # model saved without feature names
    else:
        return None, [], path, None, "The model does not list its input feature names, so the inputs cannot be matched safely."
    return model, features, path, saved_sklearn_version(path), None


def coefficients(model, features: list[str]) -> tuple[list[float], float] | None:
    """Per-feature coefficients and intercept for linear models, otherwise None."""
    try:
        coef = np.asarray(model.coef_, dtype=float).ravel()
        intercept = float(np.asarray(model.intercept_, dtype=float).ravel()[0])
        return (coef.tolist(), intercept) if len(coef) == len(features) else None
    except Exception:
        return None


def validate_inputs(values: dict[str, float], features: list[str]) -> list[str]:
    problems = []
    for name in features:
        spec, v = field_spec(name), values.get(name)
        if v is None or isinstance(v, bool) or not isinstance(v, (int, float, np.integer, np.floating)) or not math.isfinite(v):
            problems.append(f"{spec['label']}: enter a valid number.")
        elif not spec["lo"] <= v <= spec["hi"]:
            problems.append(f"{spec['label']}: must be between {spec['lo']:,} and {spec['hi']:,}.")
    return problems


def predict_price(model, features: list[str], values: dict[str, float]) -> float:
    """Exact feature names and order, as the model was trained."""
    frame = pd.DataFrame([[float(values[n]) for n in features]], columns=features)
    price = float(np.asarray(model.predict(frame)).ravel()[0])
    if not math.isfinite(price):
        raise ValueError("The model returned a non-numeric result.")
    return price


# =========================================================================== #
#  FORMATTING
# =========================================================================== #
def money(value: float) -> str:
    sign = "-" if round(value) < 0 else ""
    return f"{sign}{CURRENCY}{abs(value):,.0f}"


def show_number(value: float, kind: str) -> str:
    return f"{value:,.0f}" if kind == "int" or float(value).is_integer() else f"{value:,.2f}".rstrip("0").rstrip(".")


def esc(x) -> str:
    return html.escape(str(x))


# =========================================================================== #
#  STYLE
# =========================================================================== #
CSS = f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=Playfair+Display:wght@600;700&display=swap');
:root {{ --rose:{ROSE}; --pink:{PINK}; --blush:{BLUSH}; --cream:{CREAM}; --plum:{PLUM}; --muted:#8A5A6C; color-scheme: light; }}
html, body, .stApp {{ background:var(--cream); color:var(--plum); font-family:'Inter',system-ui,-apple-system,'Segoe UI',sans-serif; }}
.stApp [data-testid="stHeader"] {{ background:transparent; }}
#MainMenu, footer {{ visibility:hidden; }}
.block-container {{ padding-top:1.4rem; padding-bottom:2.5rem; max-width:1040px; }}
.stApp h1, .stApp h2, .stApp h3, .stApp h4 {{ font-family:'Playfair Display',Georgia,serif; color:var(--plum); }}
.stApp p, .stApp li, .stApp label, .stApp span, .stApp div[data-testid="stMarkdownContainer"] {{ color:var(--plum); }}

/* sidebar */
[data-testid="stSidebar"] {{ background:var(--pink); border-right:1px solid rgba(113,61,80,.12); }}
.hm-side-brand {{ display:flex; align-items:center; gap:12px; }}
.hm-side-brand b {{ font-family:'Playfair Display',Georgia,serif; font-size:1.55rem; letter-spacing:.06em; }}
.hm-side-p {{ font-size:.9rem; line-height:1.55; margin:12px 0 18px; }}
.hm-side-h {{ font-size:.72rem; letter-spacing:.14em; text-transform:uppercase; font-weight:700; color:#7d3b52; margin:0 0 10px; }}
.hm-side-steps {{ list-style:none; margin:0 0 20px; padding:0; display:grid; gap:10px; }}
.hm-side-steps li {{ display:flex; gap:10px; align-items:flex-start; font-size:.9rem; line-height:1.4; }}
.hm-side-steps i {{ font-style:normal; flex:none; width:24px; height:24px; border-radius:50%; background:var(--rose); color:#fff; font-weight:700; font-size:.78rem; display:grid; place-items:center; }}
.hm-side-card {{ background:#fff; border-radius:16px; padding:12px 16px; font-size:.9rem; box-shadow:0 12px 26px -20px rgba(113,61,80,.7); }}
.hm-side-card div {{ display:flex; justify-content:space-between; gap:10px; padding:6px 0; border-bottom:1px solid rgba(203,112,135,.18); }}
.hm-side-card div:last-child {{ border:0; }}
.hm-side-card span {{ color:var(--muted); }}

/* header */
.hm-header {{ background:var(--rose); border-radius:20px; padding:22px 30px; display:flex; align-items:center; gap:16px; box-shadow:0 18px 34px -24px rgba(113,61,80,.85); }}
.hm-header, .hm-header * {{ color:#fff !important; }}
.hm-logo {{ width:52px; height:52px; border-radius:15px; background:rgba(255,255,255,.2); display:grid; place-items:center; flex:none; }}
.hm-header h1 {{ font-family:'Playfair Display',Georgia,serif; font-size:2.1rem; letter-spacing:.08em; margin:0; padding:0; line-height:1.05; }}
.hm-tagline {{ margin:4px 0 0; font-size:1.15rem; font-weight:700; }}

/* panels */
.hm-h {{ font-family:'Playfair Display',Georgia,serif; font-size:1.35rem; font-weight:700; margin:2px 0 2px; }}
.hm-sub {{ margin:0 0 14px; font-size:.93rem; color:var(--muted); }}
[data-testid="stVerticalBlockBorderWrapper"]:has(.hm-h) {{ background:#fff; border:1px solid rgba(237,190,202,.9) !important; border-radius:20px; padding:1.1rem 1.2rem .6rem; box-shadow:0 16px 34px -26px rgba(113,61,80,.8); }}
.stApp [data-testid="stWidgetLabel"] p {{ font-weight:600; font-size:.95rem; }}
/* number inputs: cream fields with a soft pink border (overrides Streamlit's dark/default widget colours) */
.stApp [data-testid="stNumberInput"] div[data-baseweb="input"],
.stApp [data-testid="stNumberInput"] div[data-baseweb="base-input"],
.stApp [data-testid="stNumberInput"] div[data-baseweb="input"] > div,
.stApp [data-testid="stNumberInputContainer"],
.stApp [data-testid="stNumberInputContainer"] > div {{ background:#FFF1E4 !important; background-color:#FFF1E4 !important; }}
.stApp [data-testid="stNumberInput"] div[data-baseweb="input"] {{ border:1.5px solid var(--pink) !important; border-radius:12px !important; overflow:hidden; transition:.18s; }}
.stApp [data-testid="stNumberInput"] div[data-baseweb="input"]:hover {{ border-color:var(--rose) !important; }}
.stApp [data-testid="stNumberInput"] div[data-baseweb="input"]:focus-within {{ border-color:var(--rose) !important; box-shadow:0 0 0 4px rgba(203,112,135,.2); }}
.stApp [data-testid="stNumberInput"] input {{ background:#FFF1E4 !important; color:var(--plum) !important; -webkit-text-fill-color:var(--plum) !important; caret-color:var(--plum); font-weight:600; }}
.stApp [data-testid="stNumberInput"] button {{ background:var(--blush) !important; color:var(--plum) !important; border:0 !important; }}
.stApp [data-testid="stNumberInput"] button:hover {{ background:var(--pink) !important; }}
.stApp [data-testid="stNumberInput"] button svg {{ fill:var(--plum) !important; color:var(--plum) !important; }}
.stApp [data-testid="stTooltipIcon"] svg {{ color:var(--muted) !important; }}

/* buttons */
.stApp .stButton > button, .stApp button[kind="primary"] {{ background:var(--rose); border:0; border-radius:14px; padding:.7rem 1.2rem; box-shadow:0 14px 26px -16px rgba(113,61,80,.95); transition:.2s; }}
.stApp .stButton > button p {{ color:#fff; font-weight:700; font-size:1.1rem; }}
.stApp .stButton > button:hover {{ background:#b85f77; transform:translateY(-2px); }}
.stApp .stButton > button:focus-visible {{ outline:3px solid var(--plum); outline-offset:2px; }}
.stApp .st-key-reset_btn button {{ background:#fff; border:2px solid var(--rose); box-shadow:none; }}
.stApp .st-key-reset_btn button p {{ color:var(--plum); }}
.stApp .st-key-reset_btn button:hover {{ background:var(--blush); }}

/* result */
.hm-result {{ background:var(--blush); border-radius:20px; padding:26px 26px 24px; border-top:6px solid var(--rose); box-shadow:0 18px 34px -26px rgba(113,61,80,.9); animation:hmpop .45s ease-out; }}
.hm-result.empty {{ border-top-color:var(--pink); background:rgba(255,214,220,.55); text-align:center; padding:44px 24px; box-shadow:none; animation:none; }}
.hm-result .lbl {{ font-size:.76rem; letter-spacing:.18em; text-transform:uppercase; font-weight:700; }}
.hm-result .price {{ font-family:'Playfair Display',Georgia,serif; font-size:clamp(2.3rem,5vw,3.4rem); font-weight:700; line-height:1.1; margin:10px 0 10px; word-break:break-word; }}
.hm-result .why {{ margin:0; font-size:.92rem; line-height:1.55; }}
.hm-result .stale {{ margin:14px 0 0; padding:9px 12px; border-radius:10px; background:#fff; font-size:.85rem; }}
.hm-result.empty p {{ margin:0; font-size:.98rem; line-height:1.55; }}
.hm-table {{ width:100%; border-collapse:collapse; font-size:.93rem; }}
.hm-table th {{ text-align:left; font-size:.7rem; letter-spacing:.12em; text-transform:uppercase; color:#7d3b52; padding:8px 8px; border-bottom:2px solid var(--pink); }}
.hm-table td {{ padding:9px 8px; border-bottom:1px solid rgba(237,190,202,.7); }}
.hm-table .num {{ text-align:right; font-variant-numeric:tabular-nums; }}
.hm-foot {{ margin-top:28px; font-size:.82rem; color:var(--muted); text-align:center; }}
@keyframes hmpop {{ from {{ opacity:0; transform:translateY(8px); }} to {{ opacity:1; transform:none; }} }}
@media (max-width: 760px) {{ .hm-header {{ padding:18px; }} .hm-header h1 {{ font-size:1.7rem; }} }}
@media (prefers-reduced-motion: reduce) {{ * {{ animation:none !important; transition:none !important; }} }}
</style>
"""

LOGO = '<svg width="28" height="28" viewBox="0 0 32 32" fill="none" stroke="{c}" stroke-width="2.4" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M4 15 16 4l12 11"/><path d="M7 13v14h18V13"/><path d="M13 27v-8h6v8"/></svg>'


# =========================================================================== #
#  STATE
# =========================================================================== #
def state_key(name: str) -> str:
    return f"in_{name}"


def default_value(name: str):
    spec = field_spec(name)
    return float(spec["default"]) if spec["kind"] == "float" else int(spec["default"])


def init_state(features: list[str]) -> None:
    for name in features:
        st.session_state.setdefault(state_key(name), default_value(name))


def reset_inputs() -> None:
    """Button callback: restore the default values and clear the last result."""
    for key in [k for k in st.session_state if k.startswith("in_")]:
        st.session_state[key] = default_value(key[3:])
    st.session_state.pop("result", None)


def current_inputs(features: list[str]) -> dict:
    return {n: st.session_state[state_key(n)] for n in features}


# =========================================================================== #
#  UI SECTIONS
# =========================================================================== #
def render_sidebar(model, features) -> None:
    with st.sidebar:
        st.markdown(f'<div class="hm-side-brand">{LOGO.format(c=PLUM)}<b>{APP_NAME}</b></div>'
                    f'<p class="hm-side-p">{esc(TAGLINE)} Get an instant, machine learning estimate of a home\'s price.</p>'
                    '<p class="hm-side-h">How it works</p><ul class="hm-side-steps">'
                    '<li><i>1</i><span>Enter the property details.</span></li>'
                    '<li><i>2</i><span>The trained model calculates the price.</span></li>'
                    '<li><i>3</i><span>Review your estimate.</span></li></ul>', unsafe_allow_html=True)
        if model is not None:
            rows = [("Model", type(model).__name__), ("Inputs", len(features))]
            st.markdown('<p class="hm-side-h">Model</p><div class="hm-side-card">'
                        + "".join(f"<div><span>{esc(k)}</span><b>{esc(v)}</b></div>" for k, v in rows) + "</div>", unsafe_allow_html=True)


def render_header() -> None:
    st.markdown(f'<div class="hm-header"><span class="hm-logo">{LOGO.format(c="#fff")}</span>'
                f'<div><h1>{APP_NAME}</h1><p class="hm-tagline">{esc(TAGLINE)}</p></div></div>', unsafe_allow_html=True)


def render_form(features: list[str]) -> bool:
    """Property form. Returns True when 'Estimate value' was pressed."""
    with st.container(border=True):
        st.markdown('<div class="hm-h">Property details</div><p class="hm-sub">All fields are required.</p>', unsafe_allow_html=True)
        grid = st.columns(2)
        for i, name in enumerate(features):
            spec, unit = field_spec(name), UNIT_HINTS.get(name)
            label = spec["label"] + (f" ({unit})" if unit else "")
            with grid[i % 2]:
                if spec["kind"] == "int":
                    st.number_input(label, min_value=int(spec["lo"]), max_value=int(spec["hi"]), step=int(spec["step"]),
                                    key=state_key(name), help=spec["help"], format="%d")
                else:
                    st.number_input(label, min_value=float(spec["lo"]), max_value=float(spec["hi"]), step=float(spec["step"]),
                                    key=state_key(name), help=spec["help"], format="%.2f")
        go, reset = st.columns([3, 1])
        with go:
            clicked = st.button("Estimate value", type="primary", key="estimate_btn", use_container_width=True)
        with reset:
            st.button("Reset", key="reset_btn", on_click=reset_inputs, use_container_width=True)
    return clicked


def run_estimate(model, features: list[str]) -> None:
    values = current_inputs(features)
    problems = validate_inputs(values, features)
    if problems:
        st.session_state.pop("result", None)
        for p in problems:
            st.error(p)
        return
    try:
        st.session_state["result"] = {"price": predict_price(model, features, values), "inputs": values}
    except Exception:
        log.exception("Prediction failed")
        st.session_state.pop("result", None)
        st.error("The model could not produce an estimate for these inputs. Please check the values and try again.")


def render_result(features: list[str]) -> None:
    result = st.session_state.get("result")
    if not result:
        st.markdown('<div class="hm-result empty"><p>Enter the property details and press <b>Estimate value</b> to see the estimated price.</p></div>', unsafe_allow_html=True)
        return
    stale = result["inputs"] != current_inputs(features)
    st.markdown(f"""<div class="hm-result" role="status"><div class="lbl">Estimated price</div>
        <div class="price">{esc(money(result['price']))}</div>
        <p class="why">A machine learning estimate, not an appraisal or a guaranteed sale price.</p>
        {'<p class="stale">Inputs changed. Press <b>Estimate value</b> to update.</p>' if stale else ''}</div>""", unsafe_allow_html=True)
    if result["price"] <= 0:
        st.warning("These inputs are far outside what the model learned from, so it returns a zero or negative price. Try more typical values.")


def render_model_details(model, features, path, saved_version) -> None:
    import sklearn
    with st.expander("Model details"):
        parts = coefficients(model, features)
        if parts:
            coef, intercept = parts
            body = "".join(f'<tr><td>{esc(field_spec(n)["label"])}</td><td class="num">{c:+,.2f}</td></tr>' for n, c in zip(features, coef))
            st.markdown(f'<table class="hm-table"><thead><tr><th>Input</th><th class="num">Change in price per +1</th></tr></thead><tbody>{body}'
                        f'<tr><td><b>Intercept</b></td><td class="num">{intercept:+,.2f}</td></tr></tbody></table>', unsafe_allow_html=True)
        st.caption(f"{type(model).__name__} · {len(features)} inputs · saved with scikit-learn {saved_version or 'unknown'} · running {sklearn.__version__}. "
                   "The model file does not store currency or units.")


# =========================================================================== #
#  APP
# =========================================================================== #
def main() -> None:
    st.set_page_config(page_title=f"{APP_NAME} | {TAGLINE}", page_icon="🏡", layout="wide", initial_sidebar_state="expanded")
    st.markdown(CSS, unsafe_allow_html=True)
    model, features, path, saved_version, error = load_model()
    render_sidebar(model, features)
    render_header()

    if error:
        st.markdown(f'<div class="hm-result" style="margin-top:18px"><div class="lbl">The model could not be loaded</div><p class="why" style="margin-top:10px">{esc(error)}<br>'
                    'Put <b>model.pickle</b> next to app.py and pin the scikit-learn version the model was saved with in requirements.txt.</p></div>', unsafe_allow_html=True)
        st.stop()

    init_state(features)
    st.markdown("<div style='height:18px'></div>", unsafe_allow_html=True)
    left, right = st.columns([3, 2], gap="large")
    with left:
        clicked = render_form(features)
    if clicked:
        run_estimate(model, features)
    with right:
        render_result(features)
    render_model_details(model, features, path, saved_version)
    st.markdown(f'<div class="hm-foot">{APP_NAME} · Machine learning estimates for information only.</div>', unsafe_allow_html=True)


main()
