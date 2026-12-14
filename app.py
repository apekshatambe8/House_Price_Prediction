"""
HOMELY - Smart House Price Prediction.

A Streamlit web app that estimates a house price with your trained
scikit-learn model (model.pickle). The model is only loaded and used here;
it is never retrained or modified.

Run locally:    streamlit run app.py
Run on Render:  use the settings below.

Render settings
    Build command : pip install -r requirements.txt
    Start command : streamlit run app.py --server.port $PORT --server.address 0.0.0.0 --server.headless true --theme.base light --theme.primaryColor "#653B46" --theme.backgroundColor "#FEF0D3" --theme.secondaryBackgroundColor "#FFF1E4" --theme.textColor "#653B46"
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
TAGLINE = "Discover the estimated value of your property with Machine Learning."
BASE_DIR = Path(__file__).resolve().parent
MODEL_CANDIDATES = [os.environ.get("MODEL_PATH"), BASE_DIR / "model.pickle", BASE_DIR / "model_1.pickle"]

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("homely")

# Palette
CREAM, MAUVE, PLUM, BURGUNDY, INPUT_BG, WHITE = "#FEF0D3", "#AD7D89", "#85586E", "#653B46", "#FFF1E4", "#FFFFFF"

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
    "Year_Built": dict(label="Year Built", plain=True, kind="int", lo=1800, hi=2100, step=1, default=2000,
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


def show_number(value: float, spec: dict) -> str:
    """Display a submitted value; years are shown without a thousands separator."""
    if spec.get("plain"):
        return f"{value:.0f}"
    return f"{value:,.0f}" if spec["kind"] == "int" or float(value).is_integer() else f"{value:,.2f}".rstrip("0").rstrip(".")


def esc(x) -> str:
    return html.escape(str(x))


# =========================================================================== #
#  ILLUSTRATION  (isometric luxury house, drawn as inline SVG so it never fails to load)
# =========================================================================== #
def isometric_house_svg() -> str:
    """Build a compact isometric illustration from simple boxes, using the brand palette."""
    scale, ox, oy = 21.0, 0.0, 0.0
    pts_seen: list[tuple[float, float]] = []

    def P(x: float, y: float, z: float) -> tuple[float, float]:
        px, py = ox + (x - y) * 0.866 * scale, oy + (x + y) * 0.5 * scale - z * scale
        pts_seen.append((px, py))
        return px, py

    def poly(points, fill, stroke="none", sw=0.0, opacity=1.0) -> str:
        d = " ".join(f"{a:.1f},{b:.1f}" for a, b in (P(*p) for p in points))
        return f'<polygon points="{d}" fill="{fill}" stroke="{stroke}" stroke-width="{sw}" stroke-linejoin="round" opacity="{opacity}"/>'

    def box(x, y, z, dx, dy, dz, top, left, right, stroke="none") -> str:
        """Cuboid with its three visible faces: the +y face (left), the +x face (right) and the top."""
        return (poly([(x, y + dy, z), (x + dx, y + dy, z), (x + dx, y + dy, z + dz), (x, y + dy, z + dz)], left, stroke, .6)
                + poly([(x + dx, y, z), (x + dx, y + dy, z), (x + dx, y + dy, z + dz), (x + dx, y, z + dz)], right, stroke, .6)
                + poly([(x, y, z + dz), (x + dx, y, z + dz), (x + dx, y + dy, z + dz), (x, y + dy, z + dz)], top, stroke, .6))

    def face_y(y, x0, x1, z0, z1, fill, stroke="none", sw=0.0, opacity=1.0) -> str:   # rectangle on a left face
        return poly([(x0, y, z0), (x1, y, z0), (x1, y, z1), (x0, y, z1)], fill, stroke, sw, opacity)

    def face_x(x, y0, y1, z0, z1, fill, stroke="none", sw=0.0, opacity=1.0) -> str:   # rectangle on a right face
        return poly([(x, y0, z0), (x, y1, z0), (x, y1, z1), (x, y0, z1)], fill, stroke, sw, opacity)

    def tree(x: float, y: float, height: float = 2.4) -> str:
        (bx, by), (tx, ty) = P(x, y, 0), P(x, y, height * .45)
        cx, cy = P(x, y, height)
        r = scale * .95
        P(x, y, height + 1.2)
        return (f'<ellipse cx="{bx:.1f}" cy="{by + 2:.1f}" rx="{r * .8:.1f}" ry="{r * .35:.1f}" fill="{BURGUNDY}" opacity=".16"/>'
                f'<line x1="{bx:.1f}" y1="{by:.1f}" x2="{tx:.1f}" y2="{ty:.1f}" stroke="{BURGUNDY}" stroke-width="3" stroke-linecap="round"/>'
                f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="{r:.1f}" fill="{PLUM}"/>'
                f'<circle cx="{cx - r * .28:.1f}" cy="{cy - r * .3:.1f}" r="{r * .7:.1f}" fill="{MAUVE}"/>'
                f'<circle cx="{cx - r * .4:.1f}" cy="{cy - r * .42:.1f}" r="{r * .28:.1f}" fill="#D7B8C0"/>')

    g = []
    # ground slab, pool and path
    g.append(box(0, 0, -.55, 14, 12, .55, "#FFF7EC", "#E6CDBE", "#D4B8AA"))
    g.append(poly([(2.2, 8.7, 0), (8.2, 8.7, 0), (8.2, 11.2, 0), (2.2, 11.2, 0)], WHITE, "#E6CDBE", .8))
    g.append(poly([(2.55, 9.0, 0), (7.85, 9.0, 0), (7.85, 10.9, 0), (2.55, 10.9, 0)], "#D9BAC3"))
    g.append(poly([(3.0, 9.25, 0), (5.4, 9.25, 0), (4.9, 9.6, 0), (3.0, 9.6, 0)], WHITE, opacity=.45))
    g.append(poly([(8.9, 8.2, 0), (10.1, 8.2, 0), (10.1, 12, 0), (8.9, 12, 0)], "#F0DBCB"))
    g.append(tree(1.0, 10.8, 2.6))
    g.append(tree(0.8, 7.2, 2.0))
    g.append(tree(13.0, 0.9, 2.4))

    # main ground-floor volume
    g.append(box(2, 2, 0, 7, 6, 3, WHITE, "#FBEBDD", "#E6CFC4"))
    g.append(face_y(8, 2.5, 4.6, .7, 2.5, "url(#glass)", WHITE, 1))
    g.append(face_y(8, 5.0, 7.0, .7, 2.5, "url(#glass)", WHITE, 1))
    g.append(face_y(8, 7.5, 8.5, 0, 2.3, BURGUNDY))
    # garage
    g.append(box(9.2, 2, 0, 3.8, 4.4, 2.3, WHITE, "#F1DDCF", "#DCC3B7"))
    for k in range(5):
        y0 = 2.4 + k * .8
        g.append(face_x(13.0, y0, y0 + .7, .15, 1.9, "#C9A6AF" if k % 2 else "#D7B8C0"))
    # slim roof slab, then the cantilevered upper volume
    g.append(box(1.7, 1.7, 3, 7.7, 6.6, .22, WHITE, "#E8D2C6", "#CDB3A8"))
    g.append(box(3.6, 2.6, 3.22, 7.6, 5.0, 2.5, "#C6A2AC", PLUM, BURGUNDY))
    g.append(face_y(7.6, 4.1, 6.5, 3.75, 5.3, "url(#glassLight)", WHITE, 1))
    g.append(face_y(7.6, 7.0, 10.9, 3.75, 5.3, "url(#glassLight)", WHITE, 1))
    g.append(face_x(11.2, 3.2, 6.9, 3.75, 5.3, "url(#glassDark)", WHITE, 1))
    g.append(poly([(4.1, 7.6, 3.75), (5.2, 7.6, 3.75), (6.0, 7.6, 5.3), (4.9, 7.6, 5.3)], WHITE, opacity=.18))
    g.append(poly([(7.0, 7.6, 3.75), (8.3, 7.6, 3.75), (9.0, 7.6, 5.3), (7.7, 7.6, 5.3)], WHITE, opacity=.18))
    g.append(box(3.9, 2.9, 5.72, 6.9, 4.4, .16, WHITE, "#F1E1D6", "#D9C3B8"))
    g.append(tree(12.4, 10.6, 2.9))

    xs, ys = [p[0] for p in pts_seen], [p[1] for p in pts_seen]
    pad = 26
    x0, y0, w, h = min(xs) - pad, min(ys) - pad, max(xs) - min(xs) + 2 * pad, max(ys) - min(ys) + 2 * pad
    return (f'<svg class="hm-iso" viewBox="{x0:.0f} {y0:.0f} {w:.0f} {h:.0f}" role="img" aria-label="Isometric illustration of a modern luxury house" xmlns="http://www.w3.org/2000/svg">'
            f'<defs><linearGradient id="glass" x1="0" y1="0" x2="1" y2="1"><stop offset="0" stop-color="#E9CFD6"/><stop offset="1" stop-color="{MAUVE}"/></linearGradient>'
            f'<linearGradient id="glassLight" x1="0" y1="0" x2="1" y2="1"><stop offset="0" stop-color="#FFF1E4"/><stop offset="1" stop-color="#E4C5CD"/></linearGradient>'
            f'<linearGradient id="glassDark" x1="0" y1="0" x2="0" y2="1"><stop offset="0" stop-color="#C6A2AC"/><stop offset="1" stop-color="{MAUVE}"/></linearGradient>'
            f'<filter id="soft" x="-20%" y="-20%" width="140%" height="150%"><feDropShadow dx="0" dy="12" stdDeviation="10" flood-color="{BURGUNDY}" flood-opacity=".2"/></filter></defs>'
            f'<g filter="url(#soft)">{"".join(g)}</g></svg>')


ICON_PATHS = {
    "chip": '<rect x="6" y="6" width="12" height="12" rx="2"/><path d="M9 2v4M15 2v4M9 18v4M15 18v4M2 9h4M2 15h4M18 9h4M18 15h4"/><path d="M10 10h4v4h-4z"/>',
    "bolt": '<path d="M13 2 4 14h7l-1 8 9-12h-7z"/>',
    "insight": '<path d="M4 20V10M10 20V4M16 20v-7M22 20H2"/><path d="m4 7 6-4 6 6 5-4"/>',
    "home": '<path d="M3 11 12 3l9 8"/><path d="M5 10v10h14V10"/><path d="M10 20v-6h4v6"/>',
}


def icon(name: str, size: int = 24, color: str = BURGUNDY) -> str:
    return (f'<svg width="{size}" height="{size}" viewBox="0 0 24 24" fill="none" stroke="{color}" stroke-width="1.8" '
            f'stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">{ICON_PATHS[name]}</svg>')


# =========================================================================== #
#  STYLE
# =========================================================================== #
CSS_TEMPLATE = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=Playfair+Display:wght@600;700&display=swap');
:root { --bg:__CREAM__; --mauve:__MAUVE__; --plum:__PLUM__; --burgundy:__BURGUNDY__; --input:__INPUT__; color-scheme: light; }
html, body, .stApp { background:var(--bg); color:var(--burgundy); font-family:'Inter',system-ui,-apple-system,'Segoe UI',sans-serif; }
.stApp [data-testid="stHeader"] { background:transparent; }
#MainMenu, footer, [data-testid="stSidebar"], [data-testid="collapsedControl"], [data-testid="stSidebarCollapsedControl"] { display:none !important; visibility:hidden; }
.block-container { padding-top:1.2rem; padding-bottom:2.5rem; max-width:1100px; }
.stApp h1, .stApp h2, .stApp h3, .stApp h4 { font-family:'Playfair Display',Georgia,serif; color:var(--burgundy); }
.stApp p, .stApp li, .stApp label, .stApp span, .stApp div[data-testid="stMarkdownContainer"] { color:var(--burgundy); }

/* top bar + navigation */
.st-key-topbar { border-bottom:1px solid rgba(173,125,137,.35); padding-bottom:12px; margin-bottom:8px; }
.hm-brand { display:flex; align-items:center; gap:12px; min-height:46px; }
.hm-brand b { font-family:'Playfair Display',Georgia,serif; font-size:1.55rem; letter-spacing:.12em; }
.hm-mark { width:40px; height:40px; border-radius:12px; background:var(--burgundy); display:grid; place-items:center; }
.st-key-topbar [data-testid="stRadio"] > div { justify-content:flex-end; }
.st-key-topbar [role="radiogroup"] { gap:.3rem; justify-content:flex-end; flex-wrap:wrap; }
.st-key-topbar [role="radiogroup"] label { border-radius:999px; padding:.45rem 1.05rem; cursor:pointer; transition:.18s; background:transparent; }
.st-key-topbar [role="radiogroup"] label:hover { background:rgba(133,88,110,.12); }
.st-key-topbar [role="radiogroup"] label:has(input:checked) { background:var(--burgundy); }
.st-key-topbar [role="radiogroup"] label:has(input:checked) p { color:#fff; }
.st-key-topbar [role="radiogroup"] label p { font-weight:600; font-size:.95rem; }
.st-key-topbar [role="radiogroup"] label > div:first-child { display:none; }

/* home */
.hm-eyebrow { display:inline-block; font-size:.76rem; letter-spacing:.2em; text-transform:uppercase; font-weight:700; color:var(--plum); margin-bottom:14px; }
.hm-hero-title { font-family:'Playfair Display',Georgia,serif; font-size:clamp(2.2rem,5vw,3.5rem); line-height:1.1; font-weight:700; margin:0 0 14px; color:var(--burgundy); }
.hm-hero-tag { font-size:1.15rem; font-weight:600; line-height:1.5; margin:0 0 12px; color:var(--burgundy); }
.hm-hero-p { font-size:1rem; line-height:1.7; margin:0 0 22px; max-width:52ch; color:var(--plum); }
.hm-art { background:#fff; border:1px solid rgba(173,125,137,.28); border-radius:28px; padding:18px 18px 8px; box-shadow:0 30px 50px -34px rgba(101,59,70,.55); transition:transform .5s ease, box-shadow .5s ease; }
.hm-art:hover { transform:translateY(-5px); box-shadow:0 36px 56px -34px rgba(101,59,70,.6); }
.hm-iso { width:100%; height:auto; display:block; max-height:360px; }
.hm-features { display:grid; grid-template-columns:repeat(3,minmax(0,1fr)); gap:16px; margin-top:34px; }
.hm-feat { background:#fff; border:1px solid rgba(173,125,137,.25); border-radius:20px; padding:20px 22px; transition:.2s; }
.hm-feat:hover { transform:translateY(-3px); box-shadow:0 20px 34px -26px rgba(101,59,70,.7); border-color:var(--mauve); }
.hm-feat .ic { width:44px; height:44px; border-radius:13px; background:var(--input); display:grid; place-items:center; margin-bottom:12px; }
.hm-feat h4 { margin:0 0 4px; font-family:'Inter',sans-serif; font-size:1.02rem; font-weight:700; }
.hm-feat p { margin:0; font-size:.92rem; line-height:1.55; color:var(--plum); }

/* page headings, cards, tables */
.hm-h { font-family:'Playfair Display',Georgia,serif; font-size:1.6rem; font-weight:700; margin:10px 0 2px; color:var(--burgundy); }
.hm-sub { margin:0 0 16px; font-size:.95rem; color:var(--plum); }
.hm-card { background:#fff; border:1px solid rgba(173,125,137,.28); border-radius:20px; padding:22px 24px; box-shadow:0 18px 34px -28px rgba(101,59,70,.6); margin-bottom:16px; }
.hm-card h3 { font-size:1.2rem; margin:0 0 8px; }
.hm-card p { margin:0 0 8px; line-height:1.65; font-size:.97rem; color:var(--plum); }
.hm-card p:last-child { margin-bottom:0; }
[data-testid="stVerticalBlockBorderWrapper"]:has(.hm-formtitle) { background:#fff; border:1px solid rgba(173,125,137,.28) !important; border-radius:20px; padding:1.1rem 1.2rem .6rem; box-shadow:0 18px 34px -28px rgba(101,59,70,.6); }
.hm-formtitle { font-family:'Playfair Display',Georgia,serif; font-size:1.3rem; font-weight:700; }
.hm-table-wrap { overflow-x:auto; }
.hm-table { width:100%; border-collapse:collapse; font-size:.93rem; }
.hm-table th { text-align:left; font-size:.68rem; letter-spacing:.1em; text-transform:uppercase; color:var(--plum); padding:9px 8px; border-bottom:2px solid rgba(173,125,137,.4); }
.hm-table td { padding:10px 8px; border-bottom:1px solid rgba(173,125,137,.2); }
.hm-table-wrap .hm-table td:nth-child(2) { white-space:nowrap; }
.hm-table .num { text-align:right; font-variant-numeric:tabular-nums; }
.hm-metrics { display:grid; grid-template-columns:repeat(2,minmax(0,1fr)); gap:16px; margin-bottom:18px; }
.hm-metric { background:#fff; border:1px solid rgba(173,125,137,.28); border-radius:18px; padding:18px 22px; }
.hm-metric span { display:block; font-size:.74rem; letter-spacing:.14em; text-transform:uppercase; font-weight:700; color:var(--plum); }
.hm-metric b { display:block; font-family:'Playfair Display',Georgia,serif; font-size:2rem; margin-top:4px; }
.hm-chips { display:flex; flex-wrap:wrap; gap:10px; }
.hm-chip { background:var(--input); border:1px solid rgba(173,125,137,.4); border-radius:999px; padding:7px 16px; font-weight:600; font-size:.9rem; }

/* form widgets: all inputs use the cream input colour */
.stApp [data-testid="stWidgetLabel"] p { font-weight:600; font-size:.95rem; }
.stApp [data-testid="stNumberInput"] div[data-baseweb="input"],
.stApp [data-testid="stNumberInput"] div[data-baseweb="base-input"],
.stApp [data-testid="stNumberInput"] div[data-baseweb="input"] > div,
.stApp [data-testid="stNumberInputContainer"],
.stApp [data-testid="stNumberInputContainer"] > div { background:__INPUT__ !important; background-color:__INPUT__ !important; }
.stApp [data-testid="stNumberInput"] div[data-baseweb="input"] { border:1.5px solid rgba(173,125,137,.55) !important; border-radius:12px !important; overflow:hidden; transition:.18s; }
.stApp [data-testid="stNumberInput"] div[data-baseweb="input"]:hover { border-color:var(--plum) !important; }
.stApp [data-testid="stNumberInput"] div[data-baseweb="input"]:focus-within { border-color:var(--burgundy) !important; box-shadow:0 0 0 4px rgba(101,59,70,.14); }
.stApp [data-testid="stNumberInput"] input { background:__INPUT__ !important; color:var(--burgundy) !important; -webkit-text-fill-color:var(--burgundy) !important; caret-color:var(--burgundy); font-weight:600; }
.stApp [data-testid="stNumberInput"] button { background:#F4E2D6 !important; color:var(--burgundy) !important; border:0 !important; }
.stApp [data-testid="stNumberInput"] button:hover { background:#EBD3C6 !important; }
.stApp [data-testid="stNumberInput"] button svg { fill:var(--burgundy) !important; color:var(--burgundy) !important; }
.stApp [data-testid="stTooltipIcon"] svg { color:var(--plum) !important; }

/* buttons: burgundy primary with plum hover */
.stApp .stButton > button { background:var(--burgundy); border:2px solid var(--burgundy); border-radius:14px; padding:.68rem 1.3rem; box-shadow:0 14px 24px -16px rgba(101,59,70,.9); transition:.2s; }
.stApp .stButton > button p { color:#fff; font-weight:700; font-size:1.05rem; }
.stApp .stButton > button:hover { background:var(--plum); border-color:var(--plum); transform:translateY(-2px); }
.stApp .stButton > button:focus-visible { outline:3px solid var(--mauve); outline-offset:2px; }
.stApp .st-key-reset_btn button, .stApp .st-key-clear_btn button { background:#fff; border:2px solid var(--burgundy); box-shadow:none; }
.stApp .st-key-reset_btn button p, .stApp .st-key-clear_btn button p { color:var(--burgundy); }
.stApp .st-key-reset_btn button:hover, .stApp .st-key-clear_btn button:hover { background:var(--input); border-color:var(--burgundy); }
.stApp .st-key-start_btn button { padding:.85rem 2.2rem; }

/* result */
.hm-result { background:#fff; border:1px solid rgba(173,125,137,.28); border-radius:22px; padding:26px; box-shadow:0 22px 40px -30px rgba(101,59,70,.7); border-top:6px solid var(--burgundy); animation:hmpop .4s ease-out; }
.hm-result.empty { border-top-color:var(--mauve); text-align:center; padding:44px 24px; box-shadow:none; animation:none; background:rgba(255,255,255,.6); }
.hm-result.empty p { margin:10px 0 0; line-height:1.6; color:var(--plum); }
.hm-result .top { display:flex; align-items:center; gap:12px; }
.hm-result .ico { width:44px; height:44px; border-radius:13px; background:var(--input); display:grid; place-items:center; flex:none; }
.hm-result .lbl { font-size:.74rem; letter-spacing:.16em; text-transform:uppercase; font-weight:700; color:var(--plum); }
.hm-result .price { font-family:'Playfair Display',Georgia,serif; font-size:clamp(2.2rem,4.6vw,3.2rem); font-weight:700; line-height:1.1; margin:14px 0 6px; word-break:break-word; }
.hm-result .why { margin:0 0 16px; font-size:.9rem; line-height:1.55; color:var(--plum); }
.hm-result .stale { margin:14px 0 0; padding:9px 12px; border-radius:10px; background:var(--input); font-size:.85rem; }
.hm-details { display:grid; grid-template-columns:1fr 1fr; gap:0 22px; border-top:1px solid rgba(173,125,137,.3); padding-top:8px; }
.hm-details div { display:flex; justify-content:space-between; gap:10px; padding:8px 0; border-bottom:1px solid rgba(173,125,137,.18); font-size:.9rem; }
.hm-details span { color:var(--plum); }
.hm-foot { margin-top:30px; font-size:.82rem; color:var(--plum); text-align:center; }
@keyframes hmpop { from { opacity:0; transform:translateY(8px); } to { opacity:1; transform:none; } }
@media (max-width: 760px) {
  .hm-features, .hm-metrics { grid-template-columns:1fr; } .hm-details { grid-template-columns:1fr; }
  .hm-brand b { font-size:1.3rem; }
}
@media (prefers-reduced-motion: reduce) { * { animation:none !important; transition:none !important; } }
</style>
"""
CSS = (CSS_TEMPLATE.replace("__CREAM__", CREAM).replace("__MAUVE__", MAUVE).replace("__PLUM__", PLUM)
       .replace("__BURGUNDY__", BURGUNDY).replace("__INPUT__", INPUT_BG))


def md(markup: str) -> None:
    """Render HTML in Streamlit. Lines are joined so Markdown never mistakes indentation for code."""
    st.markdown(" ".join(line.strip() for line in markup.splitlines()), unsafe_allow_html=True)


# =========================================================================== #
#  STATE
# =========================================================================== #
PAGES = ["Home", "Predict", "History", "About"]
MAX_HISTORY = 50


def state_key(name: str) -> str:
    return f"in_{name}"


def default_value(name: str):
    spec = field_spec(name)
    return float(spec["default"]) if spec["kind"] == "float" else int(spec["default"])


def init_state(features: list[str]) -> None:
    st.session_state.setdefault("page", "Home")
    st.session_state.setdefault("history", [])
    for name in features:
        st.session_state.setdefault(state_key(name), default_value(name))


def go(page: str) -> None:
    """Button callback: switch page."""
    st.session_state["page"] = page


def reset_inputs() -> None:
    """Button callback: restore the default values and clear the last result."""
    for key in [k for k in st.session_state if k.startswith("in_")]:
        st.session_state[key] = default_value(key[3:])
    st.session_state.pop("result", None)


def clear_history() -> None:
    st.session_state["history"] = []


def current_inputs(features: list[str]) -> dict:
    return {n: st.session_state[state_key(n)] for n in features}


def add_history(price: float, inputs: dict) -> None:
    history = st.session_state.setdefault("history", [])
    number = (history[0]["n"] + 1) if history else 1
    history.insert(0, {"n": number, "time": pd.Timestamp.now().strftime("%d %b %Y, %H:%M"), "inputs": dict(inputs), "price": price})
    del history[MAX_HISTORY:]


# =========================================================================== #
#  PAGES
# =========================================================================== #
def render_topbar() -> str:
    with st.container(key="topbar"):
        left, right = st.columns([2, 3], vertical_alignment="center")
        with left:
            md(f'<div class="hm-brand"><span class="hm-mark">{icon("home", 22, "#fff")}</span><b>{APP_NAME}</b></div>')
        with right:
            st.radio("Navigation", PAGES, key="page", horizontal=True, label_visibility="collapsed")
    return st.session_state["page"]


def page_home() -> None:
    left, right = st.columns([6, 5], gap="large", vertical_alignment="center")
    with left:
        md(f"""<span class="hm-eyebrow">{APP_NAME} · Machine Learning</span>
            <h1 class="hm-hero-title">Smart House Price Prediction</h1>
            <p class="hm-hero-tag">{esc(TAGLINE)}</p>
            <p class="hm-hero-p">{APP_NAME} turns a few property details into an instant price estimate using a trained regression model.
            Enter the details, press predict and review your result. No sign-up needed.</p>""")
        st.button("Start Prediction", type="primary", key="start_btn", on_click=go, args=("Predict",))
    with right:
        md(f'<div class="hm-art">{isometric_house_svg()}</div>')
    md(f"""<div class="hm-features">
        <div class="hm-feat"><div class="ic">{icon("chip")}</div><h4>ML Powered</h4><p>Estimates come from a trained scikit-learn regression model.</p></div>
        <div class="hm-feat"><div class="ic">{icon("bolt")}</div><h4>Quick Results</h4><p>Enter seven property details and get an estimate with one click.</p></div>
        <div class="hm-feat"><div class="ic">{icon("insight")}</div><h4>Smart Insights</h4><p>See how each input moves the estimated price on the About page.</p></div>
        </div>""")


def run_prediction(model, features: list[str]) -> None:
    values = current_inputs(features)
    problems = validate_inputs(values, features)
    if problems:
        st.session_state.pop("result", None)
        for p in problems:
            st.error(p)
        return
    try:
        price = predict_price(model, features, values)
    except Exception:
        log.exception("Prediction failed")
        st.session_state.pop("result", None)
        st.error("The model could not produce an estimate for these inputs. Please check the values and try again.")
        return
    st.session_state["result"] = {"price": price, "inputs": values}
    add_history(price, values)


def render_form(features: list[str]) -> bool:
    """Property form. Returns True when 'Predict Price' was pressed."""
    with st.container(border=True):
        md('<div class="hm-formtitle">Property details</div><p class="hm-sub">All fields are required. Nothing is calculated until you press Predict Price.</p>')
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
        go_col, reset_col = st.columns([3, 1])
        with go_col:
            clicked = st.button("Predict Price", type="primary", key="predict_btn", use_container_width=True)
        with reset_col:
            st.button("Reset", key="reset_btn", on_click=reset_inputs, use_container_width=True)
    return clicked


def render_result(features: list[str]) -> None:
    result = st.session_state.get("result")
    if not result:
        md(f'<div class="hm-result empty">{icon("home", 34, MAUVE)}<p>Your estimated price will appear here after you press <b>Predict Price</b>.</p></div>')
        return
    stale = result["inputs"] != current_inputs(features)
    details = "".join(f'<div><span>{esc(field_spec(n)["label"])}</span><b>{esc(show_number(v, field_spec(n)))}</b></div>' for n, v in result["inputs"].items())
    md(f"""<div class="hm-result" role="status"><div class="top"><span class="ico">{icon("home", 24)}</span><span class="lbl">Estimated predicted price</span></div>
        <div class="price">{esc(money(result['price']))}</div>
        <p class="why">A machine learning estimate, not an appraisal or a guaranteed sale price.</p>
        <div class="hm-details">{details}</div>
        {'<p class="stale">Inputs changed. Press <b>Predict Price</b> to update.</p>' if stale else ''}</div>""")
    if result["price"] <= 0:
        st.warning("These inputs are far outside what the model learned from, so it returns a zero or negative price. Try more typical values.")


def page_predict(model, features: list[str]) -> None:
    md('<div class="hm-h">Predict house price</div><p class="hm-sub">Describe the property and get an estimate from the trained model.</p>')
    left, right = st.columns([3, 2], gap="large")
    with left:
        clicked = render_form(features)
    if clicked:
        run_prediction(model, features)
    with right:
        render_result(features)


def page_history(features: list[str]) -> None:
    history = st.session_state.get("history", [])
    md('<div class="hm-h">Prediction history</div><p class="hm-sub">History is kept for your current session only. It resets when the session ends or the page is refreshed.</p>')
    if not history:
        md(f'<div class="hm-result empty">{icon("home", 34, MAUVE)}<p>No predictions yet. Make your first prediction and it will appear here.</p></div>')
        st.button("Go to Predict", key="empty_go", on_click=go, args=("Predict",))
        return
    average = sum(h["price"] for h in history) / len(history)
    md(f'<div class="hm-metrics"><div class="hm-metric"><span>Total predictions</span><b>{len(history)}</b></div>'
       f'<div class="hm-metric"><span>Average predicted price</span><b>{esc(money(average))}</b></div></div>')
    head = "".join(f'<th class="num">{esc(field_spec(n)["label"])}</th>' for n in features)
    rows = "".join(
        f'<tr><td>{h["n"]}</td><td>{esc(h["time"])}</td><td class="num"><b>{esc(money(h["price"]))}</b></td>'
        + "".join(f'<td class="num">{esc(show_number(h["inputs"][n], field_spec(n)))}</td>' for n in features)
        + '</tr>' for h in history)
    md(f'<div class="hm-card"><div class="hm-table-wrap"><table class="hm-table"><thead><tr><th>#</th><th>Time</th><th class="num">Estimated price</th>{head}</tr></thead><tbody>{rows}</tbody></table></div></div>')
    st.button("Clear history", key="clear_btn", on_click=clear_history)


def page_about(model, features, path, saved_version) -> None:
    import sklearn
    md('<div class="hm-h">About HOMELY</div><p class="hm-sub">What it is, how it works and what powers it.</p>')
    md(f"""<div class="hm-card"><h3>Introduction</h3><p>{APP_NAME} is a house price prediction application. You describe a property with seven details and it returns an estimated price from a trained machine learning model.</p>
        <h3 style="margin-top:14px">Purpose</h3><p>{APP_NAME} shows how a trained model can be turned into a simple, usable product: clear inputs, an instant estimate and a record of the predictions made in your session.</p></div>""")

    parts = coefficients(model, features)
    formula = ""
    if parts:
        formula = ("<p>This model is a linear regression, so the estimate is a starting value plus a fixed amount for every unit of each input. "
                   "The table below lists those amounts as they are stored in the model file.</p>")
    md(f'<div class="hm-card"><h3>How the prediction works</h3><p>Your seven inputs are passed to the model in the exact order it was trained on, and the model returns one number: the estimated price.</p>{formula}</div>')

    rows = [("Algorithm", type(model).__name__), ("Input features", len(features)), ("Model file", path.name if path else "n/a"),
            ("Saved with scikit-learn", saved_version or "unknown"), ("Running scikit-learn", sklearn.__version__)]
    facts = "".join(f'<tr><td>{esc(k)}</td><td class="num"><b>{esc(v)}</b></td></tr>' for k, v in rows)
    coef_table = ""
    if parts:
        coef, intercept = parts
        body = "".join(f'<tr><td>{esc(field_spec(n)["label"])} <span style="color:{PLUM}">({esc(n)})</span></td><td class="num">{c:+,.2f}</td></tr>' for n, c in zip(features, coef))
        coef_table = (f'<table class="hm-table" style="margin-top:14px"><thead><tr><th>Input</th><th class="num">Change in price per +1</th></tr></thead><tbody>{body}'
                      f'<tr><td><b>Intercept</b> (starting value)</td><td class="num">{intercept:+,.2f}</td></tr></tbody></table>')
    md(f"""<div class="hm-card"><h3>Model information</h3><div class="hm-table-wrap"><table class="hm-table"><tbody>{facts}</tbody></table></div>{coef_table}
        <p style="margin-top:12px">All of this is read from your model file. The file does not store accuracy scores, training data, value ranges, currency or units, so none are claimed here.</p></div>""")

    chips = "".join(f'<span class="hm-chip">{t}</span>' for t in ("Python", "Streamlit", "Pandas", "NumPy", "Scikit-learn"))
    md(f'<div class="hm-card"><h3>Technologies</h3><div class="hm-chips">{chips}</div></div>')


def model_error_card(error: str) -> None:
    md(f'<div class="hm-card" style="border-left:6px solid {BURGUNDY}"><h3>The model could not be loaded</h3><p>{esc(error)}</p>'
       '<p>Put <b>model.pickle</b> next to app.py and pin the scikit-learn version it was saved with in requirements.txt.</p></div>')


# =========================================================================== #
#  APP
# =========================================================================== #
def main() -> None:
    st.set_page_config(page_title=f"{APP_NAME} | Smart House Price Prediction", page_icon="🏡", layout="wide", initial_sidebar_state="collapsed")
    st.markdown(CSS, unsafe_allow_html=True)
    model, features, path, saved_version, error = load_model()
    init_state(features or DEFAULT_FEATURES)
    page = render_topbar()

    if page == "Home":
        page_home()
    elif error:
        model_error_card(error)
    elif page == "Predict":
        page_predict(model, features)
    elif page == "History":
        page_history(features)
    else:
        page_about(model, features, path, saved_version)
    md(f'<div class="hm-foot">{APP_NAME} · Machine learning estimates for information only, not a professional appraisal.</div>')


main()
