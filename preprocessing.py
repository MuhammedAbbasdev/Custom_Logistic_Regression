"""
preprocessing.py
-----------------
All data preparation logic written manually (no sklearn preprocessing).

Responsibilities:
    - Load CSV
    - Handle missing values
    - Encode Yes/No categorical columns to 1/0
    - Standardize numeric features manually (z-score)
    - Split data into train / validation / test sets manually
"""

import numpy as np
import pandas as pd


FEATURE_COLUMNS = [
    "attendance_percentage",
    "study_hours_per_week",
    "previous_exam_score",
    "assignments_completed",
    "late_submissions",
    "class_participation_score",
    "sleep_hours_per_day",
    "internet_access",
    "part_time_job",
]

TARGET_COLUMN = "at_risk"
ID_COLUMN = "student_id"


def load_csv(path):
    """Load a CSV file into a pandas DataFrame."""
    df = pd.read_csv(path)
    return df


def handle_missing_values(df):
    """
    Fill missing numeric values with the column mean and
    missing categorical (Yes/No) values with the column mode.
    This keeps every row instead of dropping data, which matters
    on small datasets.
    """
    df = df.copy()

    numeric_cols = [
        "attendance_percentage",
        "study_hours_per_week",
        "previous_exam_score",
        "assignments_completed",
        "late_submissions",
        "class_participation_score",
        "sleep_hours_per_day",
    ]
    categorical_cols = ["internet_access", "part_time_job"]

    for col in numeric_cols:
        if col in df.columns and df[col].isnull().any():
            mean_val = df[col].mean()
            df[col] = df[col].fillna(mean_val)

    for col in categorical_cols:
        if col in df.columns and df[col].isnull().any():
            mode_val = df[col].mode()[0]
            df[col] = df[col].fillna(mode_val)

    return df


def encode_categorical(df):
    """
    Manually convert Yes/No columns into 1/0.
    No sklearn LabelEncoder used.
    """
    df = df.copy()
    mapping = {"Yes": 1, "No": 0, "yes": 1, "no": 0, 1: 1, 0: 0}

    for col in ["internet_access", "part_time_job"]:
        if col in df.columns:
            df[col] = df[col].map(mapping)
            # in case of unexpected values, fall back to 0
            df[col] = df[col].fillna(0).astype(int)

    return df


def manual_train_val_test_split(X, y, ids, train_ratio=0.70, val_ratio=0.15, seed=42):
    """
    Custom split implementation (no sklearn train_test_split).
    Shuffles indices with a fixed seed for reproducibility, then
    slices into train / validation / test according to the given ratios.
    """
    n = X.shape[0]
    rng = np.random.default_rng(seed)
    indices = np.arange(n)
    rng.shuffle(indices)

    train_end = int(n * train_ratio)
    val_end = train_end + int(n * val_ratio)

    train_idx = indices[:train_end]
    val_idx = indices[train_end:val_end]
    test_idx = indices[val_end:]

    return (
        X[train_idx], y[train_idx], ids[train_idx],
        X[val_idx], y[val_idx], ids[val_idx],
        X[test_idx], y[test_idx], ids[test_idx],
    )


class ManualStandardScaler:
    """
    Standardizes features manually using z-score normalization:
        x_scaled = (x - mean) / std

    Fit only on training data, then reused (via transform) on
    validation/test/hidden data to avoid data leakage.
    """

    def __init__(self):
        self.mean_ = None
        self.std_ = None

    def fit(self, X):
        self.mean_ = X.mean(axis=0)
        self.std_ = X.std(axis=0)
        # avoid divide-by-zero for constant columns
        self.std_[self.std_ == 0] = 1.0
        return self

    def transform(self, X):
        return (X - self.mean_) / self.std_

    def fit_transform(self, X):
        self.fit(X)
        return self.transform(X)


def prepare_dataset(path, target_column=TARGET_COLUMN, id_column=ID_COLUMN):
    """
    Full pipeline: load -> clean -> encode -> split feature/target arrays.
    Returns raw (unscaled) numpy arrays plus metadata; scaling is done
    separately in main.py so the scaler can be fit on train data only.
    """
    df = load_csv(path)
    df = handle_missing_values(df)
    df = encode_categorical(df)

    feature_cols = [c for c in FEATURE_COLUMNS if c in df.columns]

    X = df[feature_cols].to_numpy(dtype=float)
    y = df[target_column].to_numpy(dtype=float)
    ids = df[id_column].to_numpy() if id_column in df.columns else np.arange(len(df))

    return X, y, ids, feature_cols, df
