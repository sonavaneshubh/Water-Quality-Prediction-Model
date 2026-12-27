"""Home dashboard page content."""

import pandas as pd
import streamlit as st

from src.data_loader import load_dataset
from src.prediction import load_metadata
from src.ui import apply_styles, page_intro, show_disclaimer


apply_styles()
st.sidebar.markdown("# 💧 AquaSense AI")
st.sidebar.caption("WATER QUALITY INTELLIGENCE")
st.sidebar.markdown("---")

page_intro("WATER QUALITY INTELLIGENCE", "Know your water, with data.",
           "A machine-learning exploration of water quality indicators and learned potability patterns.")
st.markdown(
    '<section class="hero"><div><span class="hero-pill">DATA-DRIVEN INSIGHTS</span>'
    '<h2>Understand water quality<br>through intelligent analysis.</h2>'
    '<p>Explore dataset patterns, compare machine-learning models, and review a sample classification. '
    'Predictions are educational—not a determination of drinking-water safety.</p></div>'
    '<div class="hero-orb">💧</div></section>',
    unsafe_allow_html=True,
)
try:
    data, audit = load_dataset()
    metadata = load_metadata()
    first, second, third = st.columns(3)
    first.metric("Dataset records", f"{len(data):,}")
    second.metric("Input parameters", len(metadata["features"]))
    third.metric("Selected model", metadata["model_name"])
    left, right = st.columns([1.2, 1])
    with left:
        st.markdown('<div class="section-title">Model snapshot</div>', unsafe_allow_html=True)
        metrics = metadata["test_metrics"]
        a, b, c = st.columns(3)
        a.metric("Test accuracy", f"{metrics['accuracy']:.1%}")
        b.metric("Potable precision", f"{metrics['precision']:.1%}")
        c.metric("Potable recall", f"{metrics['recall']:.1%}")
        st.caption("Holdout scores describe this dataset split; they do not establish real-world water safety.")
    with right:
        st.markdown('<div class="section-title">Dataset class balance</div>', unsafe_allow_html=True)
        counts = data["Potability"].value_counts().reindex([0, 1], fill_value=0)
        st.bar_chart(pd.DataFrame({"Not potable (0)": [int(counts[0])], "Potable (1)": [int(counts[1])]}),
                     color=["#35c8d0", "#668bff"])
except (FileNotFoundError, ValueError, KeyError) as error:
    st.info("The dataset and trained artifacts are not available yet. Add the source CSV to `data/`, then run "
            "`python -m src.train_model` to enable dashboard metrics and predictions.")
    st.caption(str(error))

st.markdown('<div class="section-title">Explore the system</div>', unsafe_allow_html=True)
tiles = st.columns(3)
for column, icon, title, description in [
    (tiles[0], "◉", "Predict", "Review a sample against the trained model."),
    (tiles[1], "▥", "Analyze", "Explore distributions, evaluation, and model comparisons."),
    (tiles[2], "⌁", "Discover", "Explore unsupervised clusters and feature patterns."),
]:
    with column:
        st.markdown(f'<div class="info-card"><div class="card-icon">{icon}</div><h3>{title}</h3>'
                    f'<p>{description}</p></div>', unsafe_allow_html=True)
show_disclaimer()
