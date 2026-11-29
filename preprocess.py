import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from build_and_leakage_check import (
    CATEGORICAL_FEATURES,
    CLEAN_RECH_PATH,
    CLEAN_SUBS_PATH,
    NUMERIC_FEATURES,
    SNAP_DATE,
    build_modelling_table,
    split_three_way,
)


def build_preprocessor(
    num_cols: list[str] = NUMERIC_FEATURES,
    cat_cols: list[str] = CATEGORICAL_FEATURES,
) -> ColumnTransformer:
    """Create a leak-free ColumnTransformer for numeric and categorical features."""
    num_pipe = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    cat_pipe = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore")),
        ]
    )
    return ColumnTransformer(
        [
            ("num", num_pipe, num_cols),
            ("cat", cat_pipe, cat_cols),
        ]
    )


def to_dense_array(matrix) -> np.ndarray:
    """Convert sparse or dense transformed output to a dense NumPy array."""
    return matrix.toarray() if hasattr(matrix, "toarray") else np.asarray(matrix)


def main() -> None:
    for path in (CLEAN_SUBS_PATH, CLEAN_RECH_PATH):
        if not path.exists():
            raise FileNotFoundError(f"Required input file not found: {path}")

    subs_df = pd.read_csv(CLEAN_SUBS_PATH, keep_default_na=False)
    rech_df = pd.read_csv(CLEAN_RECH_PATH, keep_default_na=False)

    mod_df = build_modelling_table(subs_df, rech_df, SNAP_DATE)
    feature_cols = NUMERIC_FEATURES + CATEGORICAL_FEATURES
    X_train, X_val, X_test, y_train, _, _ = split_three_way(mod_df, feature_cols)

    preprocessor = build_preprocessor(NUMERIC_FEATURES, CATEGORICAL_FEATURES)
    preprocessor.fit(X_train, y_train)

    X_train_t = to_dense_array(preprocessor.transform(X_train))
    X_val_t = to_dense_array(preprocessor.transform(X_val))
    X_test_t = to_dense_array(preprocessor.transform(X_test))

    # Confirm zero missing values after transformation
    assert int(np.isnan(X_train_t).sum()) == 0, "NaNs found in transformed X_train"
    assert int(np.isnan(X_val_t).sum()) == 0, "NaNs found in transformed X_val"
    assert int(np.isnan(X_test_t).sum()) == 0, "NaNs found in transformed X_test"

    feature_names = preprocessor.get_feature_names_out()
    age_idx = NUMERIC_FEATURES.index("age")
    tenure_idx = NUMERIC_FEATURES.index("tenure_months")

    num_imputer = preprocessor.named_transformers_["num"].named_steps["imputer"]
    num_scaler = preprocessor.named_transformers_["num"].named_steps["scaler"]

    learned_median_age = float(num_imputer.statistics_[age_idx])
    train_tenure_mean = float(num_scaler.mean_[tenure_idx])
    full_tenure_mean = float(pd.to_numeric(mod_df["tenure_months"], errors="coerce").mean())

    print(f"Transformed output feature count: {len(feature_names)} (expected: 31)")
    print(f"Learned median age (X_train): {learned_median_age:.1f} (expected: 38.0)")
    print(f"Scaler mean tenure_months (X_train): {train_tenure_mean:.2f} (expected: 22.65)")
    print(f"Full-data mean tenure_months (all 2,400 rows): {full_tenure_mean:.2f} (expected: 22.46)")
    print("Zero NaN values confirmed across X_train, X_val, and X_test.")


if __name__ == "__main__":
    main()