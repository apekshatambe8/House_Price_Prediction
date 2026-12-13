"""
HOMELY — Discover Your Home's Value
Streamlit property valuation app. Loads your existing model; never retrains it.

Render:
  Build: pip install -r requirements.txt
  Start: streamlit run app.py --server.port $PORT --server.address 0.0.0.0
"""
from __future__ import annotations

import html
import logging
import math
import os
import pickle
import pickletools
import warnings
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

# ---------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------
APP_NAME = "HOMELY"
TAGLINE = "Discover Your Home's Value."
BASE_DIR = Path(__file__).resolve().parent
MODEL_CANDIDATES = [
    os.environ.get("MODEL_PATH"),
    BASE_DIR / "model.pickle",
    BASE_DIR / "model_1.pickle",
]

# Refined warm-neutral / mauve / burgundy palette.
CREAM = "#FEF0D3"
INPUT_CREAM = "#FFF1E4"  # Preserve the requested input-field colour.
MAUVE = "#AD7D89"
PLUM = "#85586E"
BURGUNDY = "#653B46"
WHITE = "#FFFFFF"
INK = "#4F3039"
MUTED = "#8A6870"

# Add currency / units only if they match the dataset used to train the model.
CURRENCY = ""
UNIT_HINTS: dict[str, str] = {
    # "Square_Footage": "sq ft",
    # "Lot_Size": "acres",
}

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
                     help="Use the same measurement unit as your training dataset."),
    "Garage_Size": dict(label="Garage Size", kind="int", lo=0, hi=50, step=1, default=1,
                        help="Garage size as recorded in your training dataset."),
    "Neighborhood_Quality": dict(label="Neighborhood Quality", kind="int", lo=0, hi=100, step=1, default=5,
                                 help="Quality score on the same scale as your training dataset."),
}
DEFAULT_FEATURES = list(FIELDS)

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("homely")


# ---------------------------------------------------------------------
# Model loading and prediction — existing trained model stays unchanged.
# ---------------------------------------------------------------------
def saved_sklearn_version(path: Path) -> str | None:
    try:
        strings = [arg for _, arg, _ in pickletools.genops(path.read_bytes()) if isinstance(arg, str)]
        index = strings.index("_sklearn_version")
        return strings[index + 1]
    except Exception:
        return None


@st.cache_resource(show_spinner=False)
def load_model():
    path = next((Path(candidate) for candidate in MODEL_CANDIDATES
                 if candidate and Path(candidate).is_file()), None)
    if path is None:
        return None, [], None, None, "Model file not found. Put model.pickle beside app.py."
    try:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
