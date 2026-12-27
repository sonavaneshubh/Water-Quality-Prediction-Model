"""Dataset discovery, validation, and non-destructive cleaning."""

from pathlib import Path

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
IGNORED_DIRECTORIES = {
    ".git",
    ".venv",
    "venv",
    "__pycache__",
    "models",
    "site-packages",
}


def find_dataset(root=PROJECT_ROOT):
    """Find the requested dataset, preferring its conventional filename."""
    root = Path(root).resolve()
    preferred = root / "data" / "water_potability.csv"
    if preferred.is_file():
        return preferred

    candidates = []
    for path in root.rglob("*.csv"):
        if any(part in IGNORED_DIRECTORIES or part.startswith(".") for part in path.parts):
            continue
        candidates.append(path)

    named = [path for path in candidates if path.name.lower() == "water_potability.csv"]
    if len(named) == 1:
        return named[0]
    if len(named) > 1:
        raise ValueError("Multiple water_potability.csv files were found; keep one dataset in the project.")

    matching = []
    for path in candidates:
        try:
            if "Potability" in pd.read_csv(path, nrows=0).columns:
                matching.append(path)
        except (OSError, UnicodeDecodeError, pd.errors.ParserError):
            continue
    if len(matching) == 1:
        return matching[0]
    if len(matching) > 1:
        raise ValueError("Multiple CSV files containing a Potability column were found.")
    raise FileNotFoundError(
        "No water quality CSV was found. Place water_potability.csv in the project's data folder."
    )


def load_dataset(path=None):
    """Load and validate the source CSV; return cleaned data and an audit."""
    source = Path(path).resolve() if path else find_dataset()
    try:
        source_label = source.relative_to(PROJECT_ROOT).as_posix()
    except ValueError:
        source_label = source.name
    frame = pd.read_csv(source)
    original_shape = frame.shape
    original_columns = list(frame.columns)
    unnamed_columns = [
        column for column in frame.columns
        if str(column).strip().lower().startswith("unnamed:")
    ]
    frame = frame.drop(columns=unnamed_columns)

    if "Potability" not in frame.columns:
        raise ValueError("Dataset must contain the target column 'Potability'.")

    input_features = [column for column in frame.columns if column != "Potability"]
    if not input_features:
        raise ValueError("Dataset must contain at least one input feature besides 'Potability'.")
    non_numeric = [column for column in input_features if not pd.api.types.is_numeric_dtype(frame[column])]
    if non_numeric:
        raise ValueError(f"All model input features must be numeric. Unsupported: {non_numeric}")

    target_values = frame["Potability"].dropna().unique().tolist()
    if not set(target_values).issubset({0, 1}) or len(target_values) != 2:
        raise ValueError("Potability must contain both binary classes encoded as 0 and 1.")

    duplicate_count = int(frame.duplicated().sum())
    frame = frame.drop_duplicates().copy()
    missing_target_count = int(frame["Potability"].isna().sum())
    frame = frame.dropna(subset=["Potability"]).copy()
    frame["Potability"] = frame["Potability"].astype(int)
    frame[input_features] = frame[input_features].replace([np.inf, -np.inf], np.nan)
    all_missing_features = [column for column in input_features if frame[column].isna().all()]
    if all_missing_features:
        frame = frame.drop(columns=all_missing_features)
        input_features = [column for column in input_features if column not in all_missing_features]
    if not input_features:
        raise ValueError("The dataset has no input features with any observed numeric values.")
    if frame["Potability"].nunique() != 2:
        raise ValueError("Both Potability classes must remain after removing missing target rows.")

    audit = {
        "source": source_label,
        "original_shape": list(original_shape),
        "cleaned_shape": list(frame.shape),
        "original_columns": [str(column) for column in original_columns],
        "columns": [str(column) for column in frame.columns],
        "dtypes": {str(column): str(dtype) for column, dtype in frame.dtypes.items()},
        "unnamed_columns_removed": [str(column) for column in unnamed_columns],
        "all_missing_features_removed": [str(column) for column in all_missing_features],
        "duplicate_rows_removed": duplicate_count,
        "missing_target_rows_removed": missing_target_count,
        "missing_values": {str(column): int(count) for column, count in frame.isna().sum().items()},
        "target_distribution": {
            str(int(label)): int(count) for label, count in frame["Potability"].value_counts().sort_index().items()
        },
        "features": [str(column) for column in input_features],
        "feature_statistics": {
            str(column): {
                "median": float(frame[column].median()),
                "mean": float(frame[column].mean()),
                "min": float(frame[column].min()),
                "max": float(frame[column].max()),
            }
            for column in input_features
        },
    }
    return frame, audit
