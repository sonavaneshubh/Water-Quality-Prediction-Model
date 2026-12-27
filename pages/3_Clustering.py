"""Saved K-Means clustering exploration."""

import pandas as pd
import plotly.express as px
import streamlit as st
from sklearn.decomposition import PCA

from src.data_loader import load_dataset
from src.prediction import load_clustering
from src.ui import apply_styles, page_intro, show_disclaimer


st.set_page_config(page_title="Clustering | AquaSense AI", page_icon="🫧", layout="wide")
apply_styles()
page_intro("UNSUPERVISED LEARNING", "Water quality clusters", "Explore feature-based groups; clusters are not potability or safety categories.")
try:
    data, audit = load_dataset()
    artifact = load_clustering()
except (FileNotFoundError, ValueError, KeyError) as error:
    st.warning("Clustering is available after the source dataset has been added and training has completed.")
    st.caption(str(error))
    show_disclaimer()
    st.stop()

features = artifact["features"]
imputed = artifact["imputer"].transform(data[features])
scaled = artifact["scaler"].transform(imputed)
labels = artifact["model"].predict(scaled)
clustered = data.copy()
clustered["Cluster"] = labels.astype(str)
selected_k = artifact["selected_k"]
st.markdown(f"### Selected solution · {selected_k} clusters")
left, right = st.columns(2)
with left:
    distribution = clustered["Cluster"].value_counts().sort_index().rename_axis("Cluster").reset_index(name="Records")
    st.plotly_chart(px.bar(distribution, x="Cluster", y="Records", title="Cluster distribution",
                           color="Cluster", color_discrete_sequence=px.colors.sequential.Teal), use_container_width=True)
with right:
    silhouette = pd.DataFrame(
        [{"Clusters (k)": int(k), "Silhouette score": score}
         for k, score in artifact["silhouette_scores"].items()]
    )
    st.plotly_chart(px.line(silhouette, x="Clusters (k)", y="Silhouette score", markers=True,
                            title="Silhouette analysis", color_discrete_sequence=["#35c8d0"]),
                    use_container_width=True)

st.markdown("### PCA projection")
coordinates = PCA(n_components=2, random_state=42).fit_transform(scaled)
visual = pd.DataFrame({"PC 1": coordinates[:, 0], "PC 2": coordinates[:, 1],
                       "Cluster": clustered["Cluster"], "Potability label": data["Potability"].map(
                           {0: "Not potable (0)", 1: "Potable (1)"})})
st.plotly_chart(px.scatter(visual, x="PC 1", y="PC 2", color="Cluster", symbol="Potability label",
                           opacity=0.68, title="PCA-based 2D cluster view",
                           color_discrete_sequence=px.colors.sequential.Teal), use_container_width=True)
st.caption("PCA compresses the standardized features for visualization; nearby points are similar only in this projection.")
st.markdown("### Cluster characteristics")
st.dataframe(clustered.groupby("Cluster")[features + ["Potability"]].mean().round(3),
             use_container_width=True)
show_disclaimer()
