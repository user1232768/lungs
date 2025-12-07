# app.py
import streamlit as st
import joblib
import os
import json
import pandas as pd
import numpy as np
from pathlib import Path

st.set_page_config(page_title="Lung Disease Predictor", layout="centered")

# ---------------------------
# Inline CSS
# ---------------------------
page_style = """
<style>
body { background-color: #f2f2f2; }
.main-title { text-align:center; font-size:32px; font-weight:700; color:#0a7d68; margin-bottom:10px; }
.form-box { background:white; padding:22px; border-radius:12px; width:520px; margin:auto; box-shadow:0 0 18px rgba(0,0,0,0.06); }
.row { display:flex; gap:10px; }
.col { flex:1; }
.label { font-weight:600; margin-bottom:6px; }
.result-box { margin-top:18px; background:white; padding:18px; border-radius:12px; text-align:center; font-size:20px; color:#0a7d68; font-weight:600; box-shadow:0 0 12px rgba(0,0,0,0.06); }
.muted { color:#666; font-size:13px; margin-top:6px; }
.small { font-size:12px; color:#444; }
.debug { background:#fff5f0; color:#7a2b00; padding:10px; border-radius:8px; margin-top:10px; font-size:13px; }
</style>
"""
st.markdown(page_style, unsafe_allow_html=True)
st.markdown("<h1 class='main-title'>Lung Disease Predictor</h1>", unsafe_allow_html=True)

# ---------------------------
# Helpers
# ---------------------------
def load_model(path="MODEL.PKL"):
    if not os.path.exists(path):
        return None
    try:
        m = joblib.load(path)
        return m
    except Exception as e:
        st.error(f"Error loading model from {path}: {e}")
        return None

def try_load_model_columns():
    # try a few file names commonly used to save column order
    for fname in ("MODEL_COLUMNS.json", "model_columns.json", "MODEL_COLUMNS.pkl", "model_columns.pkl"):
        if os.path.exists(fname):
            try:
                if fname.lower().endswith(".json"):
                    with open(fname, "r") as f:
                        cols = json.load(f)
                else:
                    # joblib/pickle fallback
                    cols = joblib.load(fname)
                if isinstance(cols, (list, tuple)):
                    return list(cols)
            except Exception:
                pass
    return None

def find_columns_from_csv(csv_path="lung_disease_data.csv", n_expected=None, target_names=None):
    if not os.path.exists(csv_path):
        return None, None
    try:
        df = pd.read_csv(csv_path)
    except Exception:
        return None, None
    cols = list(df.columns)
    # if user passed target / label name, drop it if present
    if target_names:
        for t in target_names:
            if t in cols:
                cols.remove(t)
    if n_expected and len(cols) == n_expected:
        return cols, df
    # if n_expected not provided, just return columns and df
    if n_expected is None:
        return cols, df
    # if nothing matched, still return cols & df (the app will warn)
    return cols, df

def is_numeric_dtype(series: pd.Series):
    return pd.api.types.is_numeric_dtype(series)

# ---------------------------
# Load Model and column info
# ---------------------------
model = load_model("MODEL.PKL")
model_cols = None
csv_df = None

if model is None:
    st.warning("MODEL.PKL not found in project folder. Please upload or place MODEL.PKL next to app.py.")
else:
    # 1) Try scikit-learn feature_names_in_
    feature_names = getattr(model, "feature_names_in_", None)
    n_features_in = getattr(model, "n_features_in_", None)
    if feature_names is not None:
        model_cols = list(feature_names)
    else:
        # 2) Try a saved columns file
        model_cols = try_load_model_columns()
        # 3) Try to infer from CSV if present
        cols_from_csv, df = find_columns_from_csv("lung_disease_data.csv", n_expected=n_features_in)
        if cols_from_csv is not None:
            csv_df = df
            # If model_cols not set, but csv columns length matches n_features_in, use it
            if model_cols is None and n_features_in is not None and len(cols_from_csv) == n_features_in:
                model_cols = cols_from_csv
            # If model_cols still None and model doesn't state n_features, but csv exists, use csv columns
            if model_cols is None and n_features_in is None:
                model_cols = cols_from_csv

# ---------------------------
# Determine final feature list (fallback)
# ---------------------------
if model is not None and model_cols is None:
    # model exists but we couldn't determine column names exactly
    # If model provides n_features_in_, we will create placeholder names so that the UI shows the expected count
    n = getattr(model, "n_features_in_", None)
    if n is not None:
        model_cols = [f"feature_{i}" for i in range(n)]
    else:
        # last-resort: use the 3 basic fields (backwards-compatible)
        model_cols = ["age", "lung_capacity", "hospital_visits"]

# If model missing entirely: still present a 3-field form so user can try, but warn
if model is None and model_cols is None:
    model_cols = ["age", "lung_capacity", "hospital_visits"]

# ---------------------------
# Build dynamic form inputs
# ---------------------------
st.markdown("<div class='form-box'>", unsafe_allow_html=True)
st.markdown("<div class='small'>Enter the inputs below. Fields are generated from the model's expected features (best-effort).</div>", unsafe_allow_html=True)

with st.form("input_form"):
    inputs = {}
    # If we have csv_df, we can use dtype and unique values to make better widgets
    for col in model_cols:
        display_label = col.replace("_", " ").title()
        # if csv exists and has this column, use its dtype/unique to choose widget
        if csv_df is not None and col in csv_df.columns:
            ser = csv_df[col]
            if is_numeric_dtype(ser):
                min_val = float(np.nanmin(ser)) if ser.notna().any() else 0.0
                max_val = float(np.nanmax(ser)) if ser.notna().any() else min_val + 100.0
                step = 1.0 if float(max_val - min_val) > 10 else 0.1
                inputs[col] = st.number_input(f"{display_label}", value=float(round(min_val, 2)), step=step)
            else:
                # categorical: build selectbox from unique values (limit to 50 unique)
                unique_vals = list(ser.dropna().unique())[:50]
                # convert to strings for display
                str_vals = [str(v) for v in unique_vals] if len(unique_vals) > 0 else ["N/A"]
                if len(str_vals) == 1:
                    # single unique value -> show as readonly text
                    inputs[col] = st.selectbox(f"{display_label}", options=str_vals, index=0)
                else:
                    inputs[col] = st.selectbox(f"{display_label}", options=str_vals)
        else:
            # CSV not present or column not in CSV -> assume numeric input
            inputs[col] = st.number_input(f"{display_label}", value=0.0, step=1.0)

    submitted = st.form_submit_button("Predict")
st.markdown("</div>", unsafe_allow_html=True)

# Optional debug box
show_debug = st.checkbox("Show debug info", value=False)

# ---------------------------
# Prediction logic
# ---------------------------
if submitted:
    if model is None:
        st.error("Model not loaded. Put MODEL.PKL in the same folder and reload the app.")
    else:
        # Build feature vector in correct order
        try:
            # Convert inputs to a single-row 2D array in the same order as model_cols
            row = []
            for col in model_cols:
                val = inputs.get(col)
                # If CSV provided and column is categorical, try to map back to original dtype:
                if csv_df is not None and col in csv_df.columns and not is_numeric_dtype(csv_df[col]):
                    # We displayed string versions for selection; try to recover original dtype if possible
                    # If original values are strings, keep them. If original were categorical encoded as ints,
                    # we attempt to map selected string back to original sample values by matching string representation.
                    orig_uniques = list(csv_df[col].dropna().unique())
                    # If the selected value string equals one of the originals (as str), return that original (preserve type)
                    matched = None
                    for u in orig_uniques:
                        if str(u) == str(val):
                            matched = u
                            break
                    if matched is not None:
                        row.append(matched)
                    else:
                        # fallback to the string representation
                        row.append(val)
                else:
                    # numeric case: ensure numpy scalar or native type
                    if isinstance(val, (np.generic, np.ndarray)):
                        row.append(np.asscalar(val))
                    else:
                        row.append(val)
            X = np.array(row).reshape(1, -1)

            # Validate feature count matches model expectation
            n_expected = getattr(model, "n_features_in_", None)
            if n_expected is not None and X.shape[1] != n_expected:
                st.error(f"Feature count mismatch: model expects {n_expected} features but you provided {X.shape[1]}.")
                st.markdown("<div class='muted'>Model feature names discovered: <code>{}</code></div>".format(model_cols), unsafe_allow_html=True)
                if show_debug:
                    st.markdown(f"<div class='debug'>X shape = {X.shape}; model.n_features_in_ = {n_expected}</div>", unsafe_allow_html=True)
            else:
                # Try prediction
                try:
                    pred = model.predict(X)
                    # If classifier with classes_, show human-friendly mapping
                    if hasattr(model, "classes_"):
                        result = pred[0]
                        st.markdown(f"<div class='result-box'>Prediction: {result}</div>", unsafe_allow_html=True)
                    else:
                        # regression style output
                        st.markdown(f"<div class='result-box'>Prediction value: {pred[0]}</div>", unsafe_allow_html=True)
                    if show_debug:
                        st.markdown(f"<div class='debug'>X = {X.tolist()}<br>model type: {type(model)}<br>model.n_features_in_ = {getattr(model, 'n_features_in_', None)}</div>", unsafe_allow_html=True)
                except Exception as e:
                    st.error(f"Prediction failed: {e}")
                    if show_debug:
                        st.exception(e)
        except Exception as e:
            st.error(f"Error preparing inputs: {e}")
            if show_debug:
                st.exception(e)

# ---------------------------
# Helpful tips area
# ---------------------------
st.markdown("<div class='muted'>If predictions fail due to feature mismatch: ensure the model was trained with a saved column order (e.g. saved as MODEL_COLUMNS.json or as attribute <code>feature_names_in_</code>), or place a training CSV named <code>lung_disease_data.csv</code> in the app folder so the UI can infer types.</div>", unsafe_allow_html=True)
