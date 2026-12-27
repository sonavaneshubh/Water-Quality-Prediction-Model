# AquaSense AI — Water Quality Intelligence System

A Streamlit application for auditing a water-potability dataset, comparing supervised classifiers, exploring dataset patterns, and running separate K-Means clustering. This is an educational and analytical project, **not** a certified drinking-water test.

> Machine learning predictions are not a substitute for certified laboratory water testing or regulatory drinking-water quality standards. Never rely solely on this model to decide whether water is safe to drink.

## Project setup

1. Use Python 3.10 or newer.
2. Put the original `water_potability.csv` file at `data/water_potability.csv`. The loader can also discover a uniquely matching CSV elsewhere under the project directory.
3. Create and activate a virtual environment, then install dependencies:

   ```powershell
   py -m venv .venv
   .\.venv\Scripts\Activate.ps1
   python -m pip install -r requirements.txt
   ```

4. Train and evaluate all six classifiers and create the supervised and clustering artifacts:

   ```powershell
   python -m src.train_model
   ```

   The command audits the source, removes unnamed index columns, duplicate rows, and all-missing features, omits missing-target rows, imputes remaining missing feature values within each training pipeline, makes a stratified 80/20 split using seed 42, and tunes every algorithm with randomized search and stratified cross-validation. Selection combines CV macro F1 (40%), potable-class F1 (35%), and potable-class precision (25%); the precision component reduces the influence of models that incorrectly label non-potable examples as potable. Test results are calculated only after model selection.

5. Launch the app:

   ```powershell
   streamlit run app.py
   ```

## Application pages

- **Home dashboard:** dataset/model summary and holdout snapshot.
- **Water quality prediction:** dynamic feature inputs initialized to dataset medians and model class scores when supported.
- **Analytics:** target balance, missingness, feature distributions, correlations, model comparison, holdout metrics, confusion matrix, report, and supported feature influence.
- **Clustering:** silhouette comparison, cluster sizes and characteristics, and PCA projection. Clusters are exploratory and do not represent safety labels.
- **About:** workflow, technologies, and limitations.

All feature inputs and prediction columns are ordered from saved training metadata. The application loads saved artifacts and does not train models during normal use.

## Dataset audit and outputs

The loader checks the CSV shape, columns, data types, missing values, duplicate rows, target distribution, numeric feature types, and binary target labels. Non-finite feature values are treated as missing. The original source file is never edited. Training writes:

```text
models/
├── water_quality_model.pkl
├── clustering_model.pkl
└── model_metadata.json
```

Metadata includes dataset audit counts/statistics, cross-validation results, selected parameters, holdout metrics, confusion matrix, and classification report. Model scores are dataset-specific, not claims about future water samples.

## Deploy to Streamlit Community Cloud

1. Add the source CSV and generate all model artifacts locally with the training command above.
2. Push `app.py`, `src/`, `pages/`, `assets/`, `requirements.txt`, and the generated `models/` artifacts to a GitHub repository. Include `data/water_potability.csv` if you want the deployed app's dataset analytics and dashboard to work; ensure your data license permits distribution.
3. In Streamlit Community Cloud, select the repository, branch, and `app.py` as the entry point, then deploy.

The app requires the model artifacts to make predictions. Training during deployment startup is intentionally not performed. Keep the model artifacts generated with the same project dependencies and dataset version you deploy. Do not commit credentials or secrets.

## Limitations

The learned classification reflects only the input data, target labels, and training procedure. It cannot detect all contaminants, validate measurement devices, or establish compliance with public-health standards. Even a high test score does not certify water. Seek certified laboratory analysis and applicable public-health guidance.

# Water-Quality-Prediction-Model
