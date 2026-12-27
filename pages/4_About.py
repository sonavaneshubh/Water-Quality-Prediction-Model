"""Project details and model limitations."""

import streamlit as st

from src.ui import apply_styles, page_intro, show_disclaimer


st.set_page_config(page_title="About | AquaSense AI", page_icon="ℹ️", layout="wide")
apply_styles()
page_intro("ABOUT AQUASENSE", "A transparent view of the project", "An educational machine-learning workflow for exploring a water-quality dataset.")
st.markdown("""
### Problem statement
Water quality datasets contain measurements that can be used to explore patterns associated with the dataset's
potability labels. A learned model can summarize those patterns, but it does not measure or certify water.

### Objectives
- Audit and validate the provided dataset before model development.
- Compare multiple supervised classifiers using stratified cross-validation and a held-out test set.
- Give additional context through exploratory visualizations and unsupervised clustering.
- Make the data processing and model limitations visible to users.

### Dataset and workflow
Place the original `water_potability.csv` in the `data/` directory. The application discovers columns dynamically,
removes unnamed index columns and duplicate rows, excludes records with missing targets, and imputes missing feature
values using training-fold medians. Features are split with stratification and `random_state=42`. Tuned estimators
are compared using CV macro F1, potable-class F1, and potable-class precision; all final test metrics are calculated
on the held-out split.

### Algorithms
Random Forest, Extra Trees, Gradient Boosting, Hist Gradient Boosting, Support Vector Machine, Logistic Regression,
and K-Means for separate unsupervised exploratory analysis.

### Technology
Python · Pandas · NumPy · scikit-learn · Joblib · Streamlit · Plotly

### Limitations
Model performance depends on this dataset's quality, population, labels, and measurement process. Dataset labels
do not establish regulatory compliance. Distribution shift, measurement error, and unrepresented contaminants may
make model outputs misleading. Clustering discovers mathematical groupings, not health or safety categories.
""")
show_disclaimer()
