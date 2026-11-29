from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, StratifiedKFold

from baseline_models import make_model_pipeline
from build_and_leakage_check import (
    CATEGORICAL_FEATURES,
    CLEAN_RECH_PATH,
    CLEAN_SUBS_PATH,
    NUMERIC_FEATURES,
    SNAP_DATE,
    build_modelling_table,
    split_three_way,
)
from select_threshold_and_eval import evaluate_at_threshold, pick_best_threshold


OUTPUTS_DIR = Path("outputs")
MODEL_PATH = OUTPUTS_DIR / "churn_model.joblib"
TEST_SCORES_PATH = OUTPUTS_DIR / "test_scores.csv"


def print_rf_top_features(rf_pipe, top_n: int = 5) -> None:
    """Print top N feature importances from fitted Random Forest pipeline."""
    feature_names = rf_pipe.named_steps["prep"].get_feature_names_out()
    importances = rf_pipe.named_steps["model"].feature_importances_

    imp_df = (
        pd.DataFrame({"feature": feature_names, "importance": importances})
        .sort_values("importance", ascending=False)
        .head(top_n)
    )
    print(f"\n=== Top {top_n} Random Forest Features ===")
    for _, row in imp_df.iterrows():
        print(f"  {row['feature']:38s}: {row['importance']:.4f}")


def print_lr_coefficients(lr_pipe, target_features: list[str]) -> None:
    """Print coefficient sign and value for selected features in fitted LogisticRegression."""
    feature_names = list(lr_pipe.named_steps["prep"].get_feature_names_out())
    coefs = lr_pipe.named_steps["model"].coef_[0]
    coef_map = dict(zip(feature_names, coefs))

    print("\n=== Logistic Regression Coefficient Signs ===")
    for feat in target_features:
        # Match either raw name or prefixed name from ColumnTransformer (e.g., num__support_calls_90d)
        matched_key = next(
            (k for k in feature_names if k == feat or k.endswith(f"__{feat}")),
            None,
        )
        if matched_key is not None:
            val = float(coef_map[matched_key])
            sign = "+" if val >= 0 else "-"
            print(f"  {matched_key:35s} | sign: {sign} | coef: {val:+.4f}")


def main() -> None:
    for path in (CLEAN_SUBS_PATH, CLEAN_RECH_PATH):
        if not path.exists():
            raise FileNotFoundError(f"Required input file not found: {path}")

    subs_df = pd.read_csv(CLEAN_SUBS_PATH, keep_default_na=False)
    rech_df = pd.read_csv(CLEAN_RECH_PATH, keep_default_na=False)

    mod_df = build_modelling_table(subs_df, rech_df, SNAP_DATE)
    feature_cols = NUMERIC_FEATURES + CATEGORICAL_FEATURES
    X_train, X_val, X_test, y_train, y_val, y_test = split_three_way(mod_df, feature_cols)

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    # Fit tuned Logistic Regression and Random Forest strictly on (X_train, y_train)
    lr_search = GridSearchCV(
        estimator=make_model_pipeline(LogisticRegression(max_iter=1000, random_state=42)),
        param_grid={"model__C": [0.01, 0.1, 1, 10, 100]},
        scoring="f1",
        cv=cv,
        n_jobs=-1,
        refit=True,
    )
    lr_search.fit(X_train, y_train)

    rf_search = GridSearchCV(
        estimator=make_model_pipeline(RandomForestClassifier(random_state=42)),
        param_grid={
            "model__n_estimators": [50, 100, 150],
            "model__max_depth": [3, 4, 5, 6, 8],
            "model__max_features": [3, 4, 5],
        },
        scoring="f1",
        cv=cv,
        n_jobs=-1,
        refit=True,
    )
    rf_search.fit(X_train, y_train)

    best_lr_pipe = lr_search.best_estimator_
    best_rf_pipe = rf_search.best_estimator_

    # (a) Feature importance and coefficient signs
    print_rf_top_features(best_rf_pipe, top_n=5)
    print_lr_coefficients(
        best_lr_pipe,
        target_features=["support_calls_90d", "tenure_months", "n_failed_6m"],
    )

    # Select threshold on validation set per model, then pick lower validation cost
    candidates = {
        "Random Forest": best_rf_pipe,
        "Logistic Regression": best_lr_pipe,
    }
    val_results = {}
    for name, pipe in candidates.items():
        val_probs = pipe.predict_proba(X_val)[:, 1]
        best_t, best_cost, _ = pick_best_threshold(y_val, val_probs)
        val_results[name] = {"pipe": pipe, "threshold": best_t, "val_cost": best_cost}

    selected_name = min(val_results, key=lambda k: val_results[k]["val_cost"])
    selected_pipe = val_results[selected_name]["pipe"]
    selected_threshold = val_results[selected_name]["threshold"]

    # (b) Persist and reload with joblib; verify identical test predictions
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(selected_pipe, MODEL_PATH)
    reloaded = joblib.load(MODEL_PATH)
    assert (reloaded.predict(X_test) == selected_pipe.predict(X_test)).all(), (
        "Reloaded model predictions do not match original pipeline predictions."
    )

    # (c) Single test evaluation & save outputs/test_scores.csv (480 rows)
    test_probs = selected_pipe.predict_proba(X_test)[:, 1]
    test_metrics = evaluate_at_threshold(y_test, test_probs, selected_threshold)

    test_scores_df = pd.DataFrame(
        {
            "subscriber_id": X_test.index.astype(str),
            "churn_probability": test_probs,
            "churned": y_test.values,
        }
    )
    assert len(test_scores_df) == 480, f"Expected 480 test rows, got {len(test_scores_df)}"
    test_scores_df.to_csv(TEST_SCORES_PATH, index=False)

    print(f"\n=== Final Selected Model: {selected_name} (threshold={selected_threshold:.2f}) ===")
    print(
        f"Test Metrics -> TN={test_metrics['tn']}, FP={test_metrics['fp']}, "
        f"FN={test_metrics['fn']}, TP={test_metrics['tp']} | "
        f"Prec={test_metrics['precision']:.3f}, Rec={test_metrics['recall']:.3f}, "
        f"F1={test_metrics['f1']:.3f}, Cost=INR {test_metrics['cost']:,}"
    )
    print(f"Saved model to: {MODEL_PATH}")
    print(f"Saved test scores ({len(test_scores_df)} rows) to: {TEST_SCORES_PATH}")


if __name__ == "__main__":
    main()