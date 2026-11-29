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


def run_grid_search(
    estimator,
    param_grid: dict[str, list],
    X_tr,
    y_tr,
    cv: StratifiedKFold,
) -> GridSearchCV:
    """Fit GridSearchCV on (X_train, y_train) using F1 scoring."""
    pipe = make_model_pipeline(estimator)
    search = GridSearchCV(
        estimator=pipe,
        param_grid=param_grid,
        scoring="f1",
        cv=cv,
        n_jobs=-1,
        refit=True,
    )
    search.fit(X_tr, y_tr)
    return search


def summarize_best(
    search: GridSearchCV, grid_name: str, combos: int, fits: int
) -> dict:
    """Extract best CV mean and std F1 along with fit counts."""
    best_idx = search.best_index_
    mean_f1 = float(search.cv_results_["mean_test_score"][best_idx])
    std_f1 = float(search.cv_results_["std_test_score"][best_idx])
    return {
        "grid": grid_name,
        "combinations": combos,
        "fits": fits,
        "best_params": search.best_params_,
        "mean_cv_f1": mean_f1,
        "std_cv_f1": std_f1,
    }


def main() -> None:
    for path in (CLEAN_SUBS_PATH, CLEAN_RECH_PATH):
        if not path.exists():
            raise FileNotFoundError(f"Required input file not found: {path}")

    subs_df = pd.read_csv(CLEAN_SUBS_PATH, keep_default_na=False)
    rech_df = pd.read_csv(CLEAN_RECH_PATH, keep_default_na=False)

    mod_df = build_modelling_table(subs_df, rech_df, SNAP_DATE)
    feature_cols = NUMERIC_FEATURES + CATEGORICAL_FEATURES
    X_train, _, _, y_train, _, _ = split_three_way(mod_df, feature_cols)

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    # 1. Logistic Regression grid: 5 combinations x 5 folds = 25 fits
    lr_grid = {
        "model__C": [0.01, 0.1, 1, 10, 100],
    }
    lr_combos = len(lr_grid["model__C"])
    lr_fits = lr_combos * cv.get_n_splits()
    lr_search = run_grid_search(
        LogisticRegression(max_iter=1000, random_state=42),
        lr_grid,
        X_train,
        y_train,
        cv,
    )

    # 2. Random Forest grid: 3 x 5 x 3 = 45 combinations x 5 folds = 225 fits
    rf_grid = {
        "model__n_estimators": [50, 100, 150],
        "model__max_depth": [3, 4, 5, 6, 8],
        "model__max_features": [3, 4, 5],
    }
    rf_combos = (
        len(rf_grid["model__n_estimators"])
        * len(rf_grid["model__max_depth"])
        * len(rf_grid["model__max_features"])
    )
    rf_fits = rf_combos * cv.get_n_splits()
    rf_search = run_grid_search(
        RandomForestClassifier(random_state=42),
        rf_grid,
        X_train,
        y_train,
        cv,
    )

    total_combos = lr_combos + rf_combos
    total_fits = lr_fits + rf_fits

    lr_summary = summarize_best(lr_search, "Logistic Regression", lr_combos, lr_fits)
    rf_summary = summarize_best(rf_search, "Random Forest", rf_combos, rf_fits)

    print("=== 5-Fold Stratified CV GridSearch Summary (X_train, scoring='f1') ===")
    for item in (lr_summary, rf_summary):
        print(
            f"{item['grid']:20s} | Combos: {item['combinations']:2d} | Fits: {item['fits']:3d} | "
            f"Best CV F1: {item['mean_cv_f1']:.3f} (+/- {item['std_cv_f1']:.3f}) | "
            f"Best: {item['best_params']}"
        )
    print(
        f"\nTotal across both grids: {total_combos} parameter combinations / "
        f"{total_fits} total fits."
    )


if __name__ == "__main__":
    main()