from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier

from build_and_leakage_check import (
    CATEGORICAL_FEATURES,
    CLEAN_RECH_PATH,
    CLEAN_SUBS_PATH,
    NUMERIC_FEATURES,
    SNAP_DATE,
    build_modelling_table,
    split_three_way,
)
from preprocess import build_preprocessor


def make_model_pipeline(estimator) -> Pipeline:
    """Wrap the leak-free preprocessor and an estimator into one Pipeline."""
    preprocessor = build_preprocessor(NUMERIC_FEATURES, CATEGORICAL_FEATURES)
    return Pipeline(
        [
            ("prep", preprocessor),
            ("model", estimator),
        ]
    )


def evaluate_model(name: str, pipe: Pipeline, X_tr, y_tr, X_val, y_val) -> dict:
    """Fit pipeline on train split and report train accuracy + validation churn metrics."""
    pipe.fit(X_tr, y_tr)
    train_preds = pipe.predict(X_tr)
    val_preds = pipe.predict(X_val)

    train_acc = accuracy_score(y_tr, train_preds)
    val_acc = accuracy_score(y_val, val_preds)
    val_prec = precision_score(y_val, val_preds, pos_label=1, zero_division=0)
    val_rec = recall_score(y_val, val_preds, pos_label=1, zero_division=0)
    val_f1 = f1_score(y_val, val_preds, pos_label=1, zero_division=0)

    return {
        "model": name,
        "train_acc": train_acc,
        "val_acc": val_acc,
        "val_prec": val_prec,
        "val_rec": val_rec,
        "val_f1": val_f1,
    }


def run_depth_sweep(X_tr, y_tr, X_val, y_val) -> pd.DataFrame:
    """Sweep DecisionTreeClassifier max_depth from 1 to 10."""
    rows = []
    for depth in range(1, 11):
        tree_pipe = make_model_pipeline(
            DecisionTreeClassifier(max_depth=depth, random_state=42)
        )
        tree_pipe.fit(X_tr, y_tr)
        tr_acc = accuracy_score(y_tr, tree_pipe.predict(X_tr))
        val_preds = tree_pipe.predict(X_val)
        val_acc = accuracy_score(y_val, val_preds)
        val_f1 = f1_score(y_val, val_preds, pos_label=1, zero_division=0)
        rows.append(
            {
                "max_depth": depth,
                "train_acc": round(float(tr_acc), 4),
                "val_acc": round(float(val_acc), 4),
                "val_f1": round(float(val_f1), 4),
            }
        )
    return pd.DataFrame(rows)


def main() -> None:
    for path in (CLEAN_SUBS_PATH, CLEAN_RECH_PATH):
        if not path.exists():
            raise FileNotFoundError(f"Required input file not found: {path}")

    subs_df = pd.read_csv(CLEAN_SUBS_PATH, keep_default_na=False)
    rech_df = pd.read_csv(CLEAN_RECH_PATH, keep_default_na=False)

    mod_df = build_modelling_table(subs_df, rech_df, SNAP_DATE)
    feature_cols = NUMERIC_FEATURES + CATEGORICAL_FEATURES
    X_train, X_val, _, y_train, y_val, _ = split_three_way(mod_df, feature_cols)

    models = [
        ("Majority Baseline (most_frequent)", DummyClassifier(strategy="most_frequent")),
        ("Logistic Regression", LogisticRegression(max_iter=1000, random_state=42)),
        ("Unrestricted Decision Tree", DecisionTreeClassifier(random_state=42)),
        ("Default Random Forest", RandomForestClassifier(n_estimators=100, random_state=42)),
    ]

    results = [
        evaluate_model(name, make_model_pipeline(est), X_train, y_train, X_val, y_val)
        for name, est in models
    ]
    results_df = pd.DataFrame(results)

    print("=== Baseline & Simple Models (Validation Set, pos_label=1) ===")
    for _, r in results_df.iterrows():
        print(
            f"{r['model']:34s} | Train Acc: {r['train_acc']:.3f} | "
            f"Val Acc: {r['val_acc']:.3f} | Val Prec: {r['val_prec']:.3f} | "
            f"Val Rec: {r['val_rec']:.3f} | Val F1: {r['val_f1']:.3f}"
        )

    sweep_df = run_depth_sweep(X_train, y_train, X_val, y_val)
    print("\n=== DecisionTree max_depth Sweep (1 to 10) ===")
    print(sweep_df.to_string(index=False))

    best_row = sweep_df.loc[sweep_df["val_f1"].idxmax()]
    print(
        f"\nPeak validation churn F1 at max_depth={int(best_row['max_depth'])} "
        f"(Val F1={best_row['val_f1']:.4f}, Train Acc={best_row['train_acc']:.4f})"
    )


if __name__ == "__main__":
    main()