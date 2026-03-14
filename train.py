"""
Train a classifier to predict IT developer level: junior/middle/senior.

Usage:
    python it_level_poc/train.py it_level_poc/data/processed -o it_level_poc/resources
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler, FunctionTransformer

_PKG_ROOT = Path(__file__).resolve().parent / "src"
if str(_PKG_ROOT) not in sys.path:
    sys.path.insert(0, str(_PKG_ROOT))

from it_level_poc.features import SkillsBinarizer


def _skills_to_list(X: pd.DataFrame) -> list[list[str]]:
    if hasattr(X, "iloc"):
        return X.iloc[:, 0].tolist()
    return list(X[:, 0])


def load_processed(data_dir: Path) -> tuple[pd.DataFrame, pd.Series]:
    data_dir = Path(data_dir)
    X_path = data_dir / "X.csv"
    y_path = data_dir / "y.csv"
    if not X_path.exists() or not y_path.exists():
        raise FileNotFoundError(f"Expected {X_path} and {y_path}. Run preprocess first.")
    X = pd.read_csv(X_path)
    y = pd.read_csv(y_path)["level"]
    return X, y


def train(data_dir: Path, out_dir: Path, seed: int = 42, test_ratio: float = 0.2) -> None:
    X, y = load_processed(data_dir)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_ratio, random_state=seed, stratify=y
    )

    numeric_features = ["salary", "age", "experience_months"]
    categorical_features = ["city", "gender"]
    skills_feature = "skills"

    # Ensure columns exist
    for c in numeric_features + categorical_features + [skills_feature]:
        if c not in X.columns:
            X[c] = np.nan

    preprocessor = ColumnTransformer(
        transformers=[
            (
                "num",
                Pipeline(
                    steps=[
                        ("imputer", SimpleImputer(strategy="median")),
                        ("scaler", StandardScaler()),
                    ]
                ),
                numeric_features,
            ),
            (
                "cat",
                Pipeline(
                    steps=[
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        (
                            "onehot",
                            OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                        ),
                    ]
                ),
                categorical_features,
            ),
            (
                "skills",
                Pipeline(
                    steps=[
                        ("to_list", FunctionTransformer(_skills_to_list, validate=False)),
                        ("bin", SkillsBinarizer(max_features=3000)),
                    ]
                ),
                [skills_feature],
            ),
        ],
        remainder="drop",
    )

    clf = LogisticRegression(
        max_iter=2000,
        class_weight="balanced",
        n_jobs=None,
    )

    model = Pipeline(steps=[("preprocess", preprocessor), ("clf", clf)])
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    report = classification_report(y_test, y_pred, digits=4)
    print(report)

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "plots").mkdir(parents=True, exist_ok=True)
    joblib.dump(model, out_dir / "model.pkl")
    with open(out_dir / "classification_report.txt", "w", encoding="utf-8") as f:
        f.write(report)

    print(f"Saved model to {out_dir / 'model.pkl'}")
    print(f"Saved report to {out_dir / 'classification_report.txt'}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Train IT level classifier.")
    parser.add_argument("data_dir", type=str, help="Processed dir (contains X.csv, y.csv)")
    parser.add_argument("-o", "--output-dir", type=str, default="it_level_poc/resources")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--test-ratio", type=float, default=0.2)
    args = parser.parse_args()
    try:
        train(Path(args.data_dir), Path(args.output_dir), seed=args.seed, test_ratio=args.test_ratio)
    except FileNotFoundError as e:
        print(e, file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

