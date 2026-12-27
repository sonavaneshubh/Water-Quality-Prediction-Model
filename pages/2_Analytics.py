"""Dataset exploration and model evaluation."""

import pandas as pd
import plotly.express as px
import streamlit as st

from src.data_loader import load_dataset
from src.prediction import load_metadata, load_model
from src.ui import apply_styles, page_intro, show_disclaimer


st.set_page_config(page_title="Analytics | AquaSense AI", page_icon="📊", layout="wide")
apply_styles()
page_intro("EXPLORATORY ANALYTICS", "Patterns behind the prediction", "Inspect the source data, holdout evaluation, and model comparison.")
try:
    data, audit = load_dataset()
    metadata = load_metadata()
    model = load_model()
except (FileNotFoundError, ValueError, KeyError) as error:
    st.warning("Analytics are available after the source dataset has been added and training has completed.")
    st.caption(str(error))
    show_disclaimer()
    st.stop()

features = metadata["features"]
st.markdown("### Dataset overview")
a, b, c, d = st.columns(4)
a.metric("Usable records", f"{len(data):,}")
b.metric("Input features", len(features))
c.metric("Duplicate rows removed", audit["duplicate_rows_removed"])
d.metric("Missing target rows removed", audit["missing_target_rows_removed"])
st.caption(f"Source: {audit['source']} · Initial shape: {tuple(audit['original_shape'])} · "
           f"Analysis shape: {tuple(audit['cleaned_shape'])}")

left, right = st.columns(2)
with left:
    counts = data["Potability"].value_counts().reindex([0, 1], fill_value=0).rename_axis("Class").reset_index(name="Records")
    counts["Class"] = counts["Class"].map({0: "Not potable (0)", 1: "Potable (1)"})
    st.plotly_chart(px.pie(counts, names="Class", values="Records", hole=0.58,
                           color_discrete_sequence=["#35c8d0", "#668bff"], title="Target distribution"),
                    use_container_width=True)
with right:
    missing = pd.Series(audit["missing_values"], name="Missing values").rename_axis("Feature").reset_index()
    st.plotly_chart(px.bar(missing, x="Feature", y="Missing values", title="Missing values by feature",
                           color_discrete_sequence=["#35c8d0"]), use_container_width=True)

st.markdown("### Feature distributions")
selected_feature = st.selectbox("Choose a feature", features)
st.plotly_chart(px.histogram(data, x=selected_feature, color="Potability", marginal="box",
                             color_discrete_map={0: "#35c8d0", 1: "#668bff"},
                             title=f"{selected_feature} by target class"),
                use_container_width=True)
st.markdown("### Feature correlation")
correlation = data[features + ["Potability"]].corr(numeric_only=True)
st.plotly_chart(px.imshow(correlation, text_auto=".2f", aspect="auto", color_continuous_scale="Teal",
                          title="Pearson correlation"), use_container_width=True)

st.markdown("### Model comparison")
comparison = metadata["model_comparison"]
comparison_rows = [
    {"Model": name, "CV macro F1": values["cv_macro_f1"],
     "CV potable F1": values["cv_potable_f1"],
     "CV potable recall": values["cv_potable_recall"],
     "CV potable precision": values["cv_potable_precision"],
     "Test accuracy": values["test"]["accuracy"],
     "Test potable F1": values["test"]["f1"]}
    for name, values in comparison.items()
]
comparison_frame = pd.DataFrame(comparison_rows).sort_values("CV macro F1", ascending=False)
st.plotly_chart(px.bar(comparison_frame, x="Model", y=["CV macro F1", "CV potable F1", "CV potable precision"],
                       barmode="group", title="Cross-validation selection metrics",
                       color_discrete_sequence=["#35c8d0", "#668bff"]), use_container_width=True)
st.dataframe(comparison_frame, hide_index=True, use_container_width=True)

metrics = metadata["test_metrics"]
left, right = st.columns(2)
with left:
    st.markdown("### Selected model holdout metrics")
    st.json({key: metrics[key] for key in ["accuracy", "precision", "recall", "f1", "macro_f1"]})
    st.caption(f"Selected through stratified CV using: {metadata['selection_criterion']}.")
with right:
    st.markdown("### Confusion matrix")
    matrix = pd.DataFrame(metrics["confusion_matrix"], index=["Actual not potable", "Actual potable"],
                          columns=["Predicted not potable", "Predicted potable"])
    st.plotly_chart(px.imshow(matrix, text_auto=True, color_continuous_scale="Teal",
                              title="Holdout confusion matrix"), use_container_width=True)
st.markdown("### Classification report")
report = pd.DataFrame(metrics["classification_report"]).T
st.dataframe(report.style.format("{:.3f}"), use_container_width=True)

classifier = model.named_steps["classifier"]
importance = getattr(classifier, "feature_importances_", None)
if importance is None and hasattr(classifier, "coef_"):
    importance = abs(classifier.coef_).mean(axis=0)
if importance is not None:
    importance_frame = pd.DataFrame({"Feature": features, "Importance": importance}).sort_values("Importance", ascending=True)
    st.markdown("### Model feature influence")
    st.plotly_chart(px.bar(importance_frame, x="Importance", y="Feature", orientation="h",
                           title="Feature importance / absolute coefficient",
                           color_discrete_sequence=["#35c8d0"]), use_container_width=True)
show_disclaimer()
