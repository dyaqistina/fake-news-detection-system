from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

from text_utils import preprocess_text


RANDOM_STATE = 42
TEST_SIZE = 0.20

# WELFake label interpretation used in this project:
# 0 = Real, 1 = Fake
LABEL_NAMES = {0: "Real", 1: "Fake"}


def load_dataset(csv_path: Path) -> tuple[pd.Series, pd.Series, dict]:
    """Load WELFake, clean missing values, combine title and text, and remove duplicates."""
    if not csv_path.exists():
        raise FileNotFoundError(
            f"Dataset not found: {csv_path}\n"
            "Place the WELFake CSV file in the data folder or pass --data PATH."
        )

    df = pd.read_csv(csv_path)

    required_columns = {"title", "text", "label"}
    missing = required_columns.difference(df.columns)
    if missing:
        raise ValueError(
            f"Missing required columns: {sorted(missing)}. "
            f"Available columns: {list(df.columns)}"
        )

    original_rows = len(df)

    df = df[["title", "text", "label"]].copy()
    df["title"] = df["title"].fillna("").astype(str)
    df["text"] = df["text"].fillna("").astype(str)
    df["label"] = pd.to_numeric(df["label"], errors="coerce")

    df = df.dropna(subset=["label"])
    df["label"] = df["label"].astype(int)
    df = df[df["label"].isin([0, 1])]

    df["combined_text"] = (
        df["title"].str.strip() + " " + df["text"].str.strip()
    ).str.strip()

    df = df[df["combined_text"].str.len() > 0]

    print("\nBefore removing duplicates:")
    print(df["label"].value_counts().sort_index())

    # Check duplicate texts with conflicting labels
    conflicting_duplicates = df.groupby("combined_text")["label"].nunique()

    conflicting_count = (conflicting_duplicates > 1).sum()

    print("\n=== DUPLICATE INVESTIGATION ===")
    print("Texts with conflicting labels:", conflicting_count)

    # Remove exact duplicates with the same label
    df = df.drop_duplicates(
        subset=["combined_text", "label"]
    ).reset_index(drop=True)

    print("Rows after removing exact duplicates:", len(df))
    print("\nClass distribution after duplicate removal:")
    print(df["label"].value_counts().sort_index())

    print("\nAfter removing duplicates:")
    print(df["label"].value_counts().sort_index())

    cleaning_summary = {
        "original_rows": int(original_rows),
        "usable_rows": int(len(df)),
        "removed_rows": int(original_rows - len(df)),
        "class_distribution": {
            LABEL_NAMES.get(int(k), str(k)): int(v)
            for k, v in df["label"].value_counts().sort_index().items()
        },
    }

    return df["combined_text"], df["label"], cleaning_summary


def build_models() -> dict[str, Pipeline]:
    """Create the three model pipelines required by the FYP."""
    tfidf_settings = dict(
        preprocessor=preprocess_text,
        tokenizer=str.split,
        token_pattern=None,
        lowercase=False,
        ngram_range=(1, 1),
        norm="l2",
        min_df=2,
        max_df=0.95,
        max_features=50_000,
        sublinear_tf=True,
        dtype=np.float32,
    )

    return {
        "Naive Bayes": Pipeline(
            [
                ("tfidf", TfidfVectorizer(**tfidf_settings)),
                ("classifier", MultinomialNB(alpha=1.0)),
            ]
        ),
        "Random Forest": Pipeline(
            [
                ("tfidf", TfidfVectorizer(**tfidf_settings)),
                (
                    "classifier",
                    RandomForestClassifier(
                        n_estimators=300,
                        max_depth=None,
                        min_samples_split=2,
                        min_samples_leaf=1,
                        max_features="sqrt",
                        class_weight="balanced",
                        random_state=RANDOM_STATE,
                        n_jobs=-1,
                    ),
                ),
            ]
        ),
        "Support Vector Machine": Pipeline(
            [
                ("tfidf", TfidfVectorizer(**tfidf_settings)),
                (
                    "classifier",
                    LinearSVC(
                        C=1.0,
                        class_weight="balanced",
                        random_state=RANDOM_STATE,
                    ),
                ),
            ]
        ),
    }


def calculate_test_metrics(y_true: pd.Series, y_pred) -> dict[str, float]:
    """Calculate the four evaluation metrics specified in the study."""
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(
            y_true, y_pred, average="weighted", zero_division=0
        ),
        "recall": recall_score(
            y_true, y_pred, average="weighted", zero_division=0
        ),
        "f1_score": f1_score(
            y_true, y_pred, average="weighted", zero_division=0
        ),
    }


def main(data_path: Path, output_dir: Path, model_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    model_dir.mkdir(parents=True, exist_ok=True)

    print("Loading and preparing WELFake dataset...")
    X, y, cleaning_summary = load_dataset(data_path)
    print("\n=== DATA CLEANING SUMMARY ===")
    print("Original data:", cleaning_summary["original_rows"])
    print("After cleaning:", cleaning_summary["usable_rows"])
    print("Data removed:", cleaning_summary["removed_rows"])
    print("Class distribution:")
    print(cleaning_summary["class_distribution"])

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y,
    )

    split_summary = {
        "training_rows": int(len(X_train)),
        "testing_rows": int(len(X_test)),
        "test_size": TEST_SIZE,
        "random_state": RANDOM_STATE,
    }

    cv = StratifiedKFold(
        n_splits=5,
        shuffle=True,
        random_state=RANDOM_STATE,
    )

    scoring = {
        "accuracy": "accuracy",
        "precision": "precision_weighted",
        "recall": "recall_weighted",
        "f1_score": "f1_weighted",
    }

    results = []
    fitted_models = {}
    confusion_matrices = {}

    for model_name, pipeline in build_models().items():
        print(f"\nTraining {model_name}...")

        cv_scores = cross_validate(
            pipeline,
            X_train,
            y_train,
            cv=cv,
            scoring=scoring,
            n_jobs=-1,
            return_train_score=False,
        )

        # Measure final model training time only
        start_time = time.perf_counter()
        pipeline.fit(X_train, y_train)
        training_elapsed = time.perf_counter() - start_time

        y_pred = pipeline.predict(X_test)

        test_metrics = calculate_test_metrics(y_test, y_pred)

        result = {
            "model": model_name,
            "cv_accuracy": cv_scores["test_accuracy"].mean(),
            "cv_precision": cv_scores["test_precision"].mean(),
            "cv_recall": cv_scores["test_recall"].mean(),
            "cv_f1_score": cv_scores["test_f1_score"].mean(),
            "test_accuracy": test_metrics["accuracy"],
            "test_precision": test_metrics["precision"],
            "test_recall": test_metrics["recall"],
            "test_f1_score": test_metrics["f1_score"],
            "training_seconds": training_elapsed,
        }
        results.append(result)
        fitted_models[model_name] = pipeline
        confusion_matrices[model_name] = confusion_matrix(
            y_test, y_pred, labels=[1, 0]
        )

        print(
            f"{model_name}: "
            f"CV F1={result['cv_f1_score']:.4f}, "
            f"Test F1={result['test_f1_score']:.4f}"
        )

    # Select the best model using mean 5-fold CV F1-score, not the held-out test set.
    # The test set remains reserved for final unbiased performance reporting.
    results_df = pd.DataFrame(results).sort_values(
    by=["cv_f1_score", "cv_accuracy"],
    ascending=False,
    )
    results_df.to_csv(output_dir / "model_metrics.csv", index=False)

    best_model_name = results_df.iloc[0]["model"]
    best_model = fitted_models[best_model_name]
    joblib.dump(best_model, model_dir / "best_model.joblib")

    # Save a confusion matrix for every model so the dashboard can compare them.
    for model_name, cm in confusion_matrices.items():
        safe_name = model_name.lower().replace(" ", "_")
        cm_df = pd.DataFrame(
            cm,
            index=["Actual Fake", "Actual Real"],
            columns=["Predicted Fake", "Predicted Real"],
        )
        cm_df.to_csv(output_dir / f"{safe_name}_confusion_matrix.csv")

    # Keep the best-model file for backward compatibility.
    best_cm_df = pd.DataFrame(
        confusion_matrices[best_model_name],
        index=["Actual Fake", "Actual Real"],
        columns=["Predicted Fake", "Predicted Real"],
    )
    best_cm_df.to_csv(output_dir / "best_model_confusion_matrix.csv")

    metadata = {
        "best_model": best_model_name,
        "selection_metric": "cv_f1_score",
        "label_names": {str(k): v for k, v in LABEL_NAMES.items()},
        "dataset_cleaning": cleaning_summary,
        "data_split": split_summary,
        "tfidf": {
            "feature": "unigram",
            "normalisation": "L2",
            "max_features": 50_000,
            "min_df": 2,
            "max_df": 0.95,
            "fit_scope": "training data only through the scikit-learn pipeline",
        },
        "evaluation_average": "weighted",
        "confusion_matrices": {
            "Naive Bayes": "results/naive_bayes_confusion_matrix.csv",
            "Random Forest": "results/random_forest_confusion_matrix.csv",
            "Support Vector Machine": "results/support_vector_machine_confusion_matrix.csv",
        },
    }
    (model_dir / "metadata.json").write_text(
        json.dumps(metadata, indent=2),
        encoding="utf-8",
    )

    print("\nTraining completed.")
    print(f"Best model: {best_model_name}")
    print(f"Saved model: {model_dir / 'best_model.joblib'}")
    print(f"Saved metrics: {output_dir / 'model_metrics.csv'}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Train and evaluate fake-news classification models."
    )
    parser.add_argument(
        "--data",
        type=Path,
        default=Path("data/WELFake_Dataset.csv"),
        help="Path to the WELFake CSV dataset.",
    )
    parser.add_argument(
        "--results",
        type=Path,
        default=Path("results"),
        help="Directory for evaluation results.",
    )
    parser.add_argument(
        "--models",
        type=Path,
        default=Path("models"),
        help="Directory for trained model files.",
    )
    args = parser.parse_args()

    main(args.data, args.results, args.models)
