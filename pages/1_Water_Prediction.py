"""Sample-level water quality prediction."""

import streamlit as st

from src.prediction import load_metadata, load_model, predict_sample
from src.ui import apply_styles, page_intro, show_disclaimer


st.set_page_config(page_title="Predict | AquaSense AI", page_icon="💧", layout="wide")
apply_styles()
page_intro("MODEL INFERENCE", "Water quality prediction", "Enter measured values to view the model's learned classification.")
try:
    metadata = load_metadata()
    model = load_model()
    features = metadata["features"]
    statistics = metadata["dataset_audit"]["feature_statistics"]
except (FileNotFoundError, KeyError) as error:
    st.warning("Prediction is unavailable until the dataset has been used to train the model.")
    st.caption(str(error))
    show_disclaimer()
    st.stop()

labels = {
    "pH": "pH",
    "Hardness": "Hardness (mg/L as CaCO₃)",
    "Solids": "Total dissolved solids (ppm)",
    "Chloramines": "Chloramines (ppm)",
    "Sulfate": "Sulfate (mg/L)",
    "Conductivity": "Conductivity (μS/cm)",
    "Organic_carbon": "Organic carbon (ppm)",
    "Trihalomethanes": "Trihalomethanes (μg/L)",
    "Turbidity": "Turbidity (NTU)",
}


def reset_values():
    for feature in features:
        st.session_state.pop(f"input_{feature}", None)


st.markdown('<div class="form-panel">Values start at the corresponding dataset median. Use laboratory measurements '
            'for the most meaningful comparison.</div>', unsafe_allow_html=True)
values = {}
with st.form("prediction_form"):
    columns = st.columns(3)
    for index, feature in enumerate(features):
        stats = statistics[feature]
        low, high = float(stats["min"]), float(stats["max"])
        default = min(max(float(stats["median"]), low), high)
        step = max((high - low) / 1000, 0.001)
        has_range = low < high
        with columns[index % 3]:
            values[feature] = st.number_input(
                labels.get(feature, feature.replace("_", " ")),
                min_value=low if has_range else None,
                max_value=high if has_range else None,
                value=default,
                step=step,
                key=f"input_{feature}",
                help=f"Dataset range: {low:.3g}–{high:.3g}",
                disabled=not has_range,
            )
    predict = st.form_submit_button("Analyze sample", type="primary", use_container_width=True)
st.button("Reset values to dataset medians", on_click=reset_values)

if predict:
    try:
        with st.spinner("Analyzing sample against the trained model..."):
            result, probabilities, ordered = predict_sample(values, features, model)
        label = "POTABLE" if result == 1 else "NOT POTABLE"
        tone = "result-positive" if result == 1 else "result-caution"
        st.markdown(f'<div class="result-card {tone}"><span>MODEL CLASSIFICATION</span><h2>{label}</h2>'
                    '<p>Learned classification only; this result does not verify safety.</p></div>',
                    unsafe_allow_html=True)
        if probabilities is not None:
            st.markdown("#### Model class scores")
            st.caption("These are model scores, not guaranteed real-world safety probabilities.")
            score_cols = st.columns(2)
            for column, class_id, class_name in zip(score_cols, [0, 1], ["Not potable", "Potable"]):
                column.metric(class_name, f"{probabilities.get(class_id, 0.0):.1%}")
        with st.expander("Review submitted measurements"):
            st.dataframe(ordered.T.rename(columns={0: "Value"}), use_container_width=True)
    except (ValueError, KeyError, TypeError) as error:
        st.error("The entered measurements could not be evaluated. Check each value and try again.")
        st.caption(str(error))
show_disclaimer()
