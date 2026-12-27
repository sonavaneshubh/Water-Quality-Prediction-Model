"""Train, compare, evaluate, and persist the AquaSense models."""

import json
from pathlib import Path

import joblib
import numpy as np
from sklearn.cluster import KMeans
from sklearn.ensemble import (
    ExtraTreesClassifier,
    GradientBoostingClassifier,
    HistGradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.metrics import f1_score, make_scorer, precision_score, recall_score, silhouette_score
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold, train_test_split
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler

from src.data_loader import PROJECT_ROOT, load_dataset
from src.evaluate_model import evaluate_predictions
from src.preprocessing import make_pipeline


RANDOM_STATE = 42
MODEL_DIR = PROJECT_ROOT / "models"


def _models_and_search_spaces():
    return {
        "Random Forest": (
            RandomForestClassifier(random_state=RANDOM_STATE, class_weight="balanced"),
            {"classifier__n_estimators": [150, 250, 400], "classifier__max_depth": [None, 12, 24],
             "classifier__min_samples_leaf": [1, 2, 4], "classifier__max_features": ["sqrt", 0.8]},
            False,
        ),
        "Extra Trees": (
            ExtraTreesClassifier(random_state=RANDOM_STATE, class_weight="balanced"),
            {"classifier__n_estimators": [150, 250, 400], "classifier__max_depth": [None, 12, 24],
             "classifier__min_samples_leaf": [1, 2, 4], "classifier__max_features": ["sqrt", 0.8]},
            False,
        ),
        "Gradient Boosting": (
            GradientBoostingClassifier(random_state=RANDOM_STATE),
            {"classifier__n_estimators": [80, 120, 180], "classifier__learning_rate": [0.03, 0.06, 0.1],
             "classifier__max_depth": [1, 2, 3], "classifier__min_samples_leaf": [2, 5, 10]},
            False,
        ),
        "Hist Gradient Boosting": (
            HistGradientBoostingClassifier(random_state=RANDOM_STATE),
            {"classifier__max_iter": [100, 160, 240], "classifier__learning_rate": [0.03, 0.06, 0.1],
             "classifier__max_leaf_nodes": [15, 25, 31], "classifier__l2_regularization": [0.0, 0.5, 1.0]},
            False,
        ),
        "Support Vector Machine": (
            SVC(probability=True, class_weight="balanced", random_state=RANDOM_STATE),
            {"classifier__C": [0.1, 1.0, 5.0, 10.0], "classifier__kernel": ["rbf", "linear"],
             "classifier__gamma": ["scale", "auto"]},
            True,
        ),
        "Logistic Regression": (
            LogisticRegression(max_iter=2000, class_weight="balanced", random_state=RANDOM_STATE),
            {"classifier__C": [0.03, 0.1, 0.3, 1.0, 3.0, 10.0]},
            True,
        ),
    }


def _refit_score(cv_results):
    """Prioritize potable precision while accounting for F1 and recall."""
    return int(np.argmax(
        0.4 * cv_results["mean_test_macro_f1"]
        + 0.35 * cv_results["mean_test_potable_f1"]
        + 0.25 * cv_results["mean_test_potable_precision"]
    ))


def _train_clustering(features, output_path):
    imputer = SimpleImputer(strategy="median", keep_empty_features=True)
    imputed = imputer.fit_transform(features)
    scaler = StandardScaler().fit(imputed)
    scaled = scaler.transform(imputed)
    max_clusters = min(7, len(features) - 1)
    if max_clusters < 2:
        raise ValueError("At least three usable samples are required for clustering.")
    scores = {}
    for count in range(2, max_clusters + 1):
        candidate = KMeans(n_clusters=count, random_state=RANDOM_STATE, n_init=10)
        labels = candidate.fit_predict(scaled)
        if len(np.unique(labels)) > 1:
            scores[str(count)] = float(silhouette_score(scaled, labels))
    if not scores:
        raise ValueError("K-Means did not produce multiple valid clusters for silhouette analysis.")
    best_count = int(max(scores, key=scores.get))
    model = KMeans(n_clusters=best_count, random_state=RANDOM_STATE, n_init=10).fit(scaled)
    joblib.dump(
        {"imputer": imputer, "scaler": scaler, "model": model, "features": list(features.columns),
         "silhouette_scores": scores, "selected_k": best_count},
        output_path,
    )
    return {"selected_k": best_count, "silhouette_scores": scores}


def train():
    frame, audit = load_dataset()
    features = frame[audit["features"]]
    target = frame["Potability"]
    x_train, x_test, y_train, y_test = train_test_split(
        features, target, test_size=0.2, random_state=RANDOM_STATE, stratify=target
    )
    class_counts = y_train.value_counts()
    folds = min(3, int(class_counts.min()))
    if folds < 2:
        raise ValueError("Each class needs at least two training examples for stratified cross-validation.")

    cv = StratifiedKFold(n_splits=folds, shuffle=True, random_state=RANDOM_STATE)
    potable_recall = make_scorer(recall_score, pos_label=1, zero_division=0)
    potable_precision = make_scorer(precision_score, pos_label=1, zero_division=0)
    potable_f1 = make_scorer(f1_score, pos_label=1, zero_division=0)
    scoring = {
        "accuracy": "accuracy",
        "macro_f1": "f1_macro",
        "potable_recall": potable_recall,
        "potable_precision": potable_precision,
        "potable_f1": potable_f1,
    }
    comparisons = {}
    candidates = {}

    for name, (estimator, space, scale) in _models_and_search_spaces().items():
        search = RandomizedSearchCV(
            make_pipeline(estimator, scale=scale),
            param_distributions=space,
            n_iter=min(8, int(np.prod([len(values) for values in space.values()]))),
            scoring=scoring,
            refit=_refit_score,
            cv=cv,
            random_state=RANDOM_STATE,
            n_jobs=-1,
            error_score="raise",
            return_train_score=False,
        )
        search.fit(x_train, y_train)
        best_index = search.best_index_
        candidate = search.best_estimator_
        test_metrics = evaluate_predictions(y_test, candidate.predict(x_test))
        mean_macro_f1 = float(search.cv_results_["mean_test_macro_f1"][best_index])
        mean_potable_recall = float(search.cv_results_["mean_test_potable_recall"][best_index])
        mean_potable_precision = float(search.cv_results_["mean_test_potable_precision"][best_index])
        mean_potable_f1 = float(search.cv_results_["mean_test_potable_f1"][best_index])
        comparisons[name] = {
            "cv_macro_f1": mean_macro_f1,
            "cv_potable_recall": mean_potable_recall,
            "cv_potable_precision": mean_potable_precision,
            "cv_potable_f1": mean_potable_f1,
            "cv_selection_score": (
                0.4 * mean_macro_f1 + 0.35 * mean_potable_f1 + 0.25 * mean_potable_precision
            ),
            "test": test_metrics,
            "best_parameters": search.best_params_,
        }
        candidates[name] = candidate
        print(f"{name}: CV macro F1={mean_macro_f1:.4f}, potable recall={mean_potable_recall:.4f}, "
              f"potable precision={mean_potable_precision:.4f}, test accuracy={test_metrics['accuracy']:.4f}")

    selected_name = max(comparisons, key=lambda name: comparisons[name]["cv_selection_score"])
    selected_model = candidates[selected_name]
    selected_metrics = comparisons[selected_name]["test"]
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    model_path = MODEL_DIR / "water_quality_model.pkl"
    joblib.dump(selected_model, model_path)
    clustering = _train_clustering(features, MODEL_DIR / "clustering_model.pkl")

    metadata = {
        "model_name": selected_name,
        "features": audit["features"],
        "target": "Potability",
        "random_state": RANDOM_STATE,
        "test_size": 0.2,
        "cross_validation_folds": folds,
        "selection_criterion": (
            "0.4 * CV macro F1 + 0.35 * CV potable-class F1 + "
            "0.25 * CV potable-class precision"
        ),
        "test_metrics": selected_metrics,
        "model_comparison": comparisons,
        "dataset_audit": audit,
        "clustering": clustering,
    }
    metadata_path = MODEL_DIR / "model_metadata.json"
    metadata_path.write_text(json.dumps(metadata, indent=2, allow_nan=False), encoding="utf-8")
    print(f"\nSelected model: {selected_name}")
    print(f"Test metrics: {json.dumps(selected_metrics, indent=2)}")
    print(f"Saved artifacts to {MODEL_DIR}")
    return metadata


if __name__ == "__main__":
    train()
