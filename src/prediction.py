"""Artifact loading and ordered prediction helpers."""

import json
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

from src.data_loader import PROJECT_ROOT


@st.cache_resource
def load_model():
    path = PROJECT_ROOT / "models" / "water_quality_model.pkl"
    if not path.is_file():
        raise FileNotFoundError("Trained model not found. Run `python -m src.train_model` first.")
    return joblib.load(path)


@st.cache_data
def load_metadata():
    path = PROJECT_ROOT / "models" / "model_metadata.json"
    if not path.is_file():
        raise FileNotFoundError("Model metadata not found. Run `python -m src.train_model` first.")
    return json.loads(path.read_text(encoding="utf-8"))


@st.cache_resource
def load_clustering():
    path = PROJECT_ROOT / "models" / "clustering_model.pkl"
    if not path.is_file():
        raise FileNotFoundError("Clustering artifact not found. Run `python -m src.train_model` first.")
    return joblib.load(path)


def predict_sample(values, features, model):
    ordered = pd.DataFrame([{name: values[name] for name in features}], columns=features)
    prediction = int(model.predict(ordered)[0])
    probabilities = None
    if hasattr(model, "predict_proba"):
        scores = model.predict_proba(ordered)[0]
        probabilities = {int(label): float(score) for label, score in zip(model.classes_, scores)}
    return prediction, probabilities, ordered
