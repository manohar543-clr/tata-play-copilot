from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


CLEAN_SUBS_PATH = Path("data/clean/subscribers.csv")
CLEAN_RECH_PATH = Path("data/clean/recharges.csv")
SNAP_DATE = pd.Timestamp("2026-03-31")

NUMERIC_FEATURES = [
    "tenure_months",
    "age",
    "add_on_count",
    "monthly_recharge_inr",
    "hours_watched_per_week",
    "hd_hours_per_week",
    "sports_hours_per_week",
    "channels_watched",
    "support_calls_90d",
    "n_success_6m",
    "n_failed_6m",
    "recency_days",
]

CATEGORICAL_FEATURES = [
    "city",
    "plan_id",
    "payment_mode",
    "auto_renew",
]

LEAKY_NUMERIC_COL = "next_cycle_recharge_inr"
LEAKY_CATEGORICAL_COL = "closure_request_logged"


def normalise_missing_strings(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    """Convert blank strings or common null tokens to np.nan on target columns."""
    out = df.copy()
    missing_tokens = {"", "n/a", "nan", "none", "null"}
    for col in cols:
        if col in out.columns:
            cleaned = out[col].astype(str).str.strip()
            out[col] = cleaned.where(~cleaned.str.lower().isin(missing_tokens), np.nan)
    return out


def build_modelling_table(
    subs_df: pd.DataFrame,
    rech_df: pd.DataFrame,
    snap_date: pd.Timestamp = SNAP_DATE,
) -> pd.DataFrame:
    """Join recharge features as of SNAP_DATE and return the modelling table."""
    subs = subs_df.copy()
    subs["subscriber_id"] = subs["subscriber_id"].astype(str).str.strip()

    rech = rech_df.copy()
    rech["subscriber_id"] = rech["subscriber_id"].astype(str).str.strip()
    rech["status_clean"] = rech["status"].astype(str).str.strip().str.lower()
    rech["recharge_date_ts"] = pd.to_datetime(rech["recharge_date"], errors="coerce")

    # Only include recharges on or before the snapshot date
    rech = rech[rech["recharge_date_ts"].notna() & (rech["recharge_date_ts"] <= snap_date)]

    success_rech = rech[rech["status_clean"] == "success"]
    success_agg = (
        success_rech.groupby("subscriber_id", as_index=False)
        .agg(
            n_success_6m=("recharge_id", "count"),
            last_success_date=("recharge_date_ts", "max"),
        )
    )
    success_agg["recency_days"] = (snap_date - success_agg["last_success_date"]).dt.days
    success_agg = success_agg[["subscriber_id", "n_success_6m", "recency_days"]]

    failed_rech = rech[rech["status_clean"] == "failed"]
    failed_agg = (
        failed_rech.groupby("subscriber_id", as_index=False)
        .agg(n_failed_6m=("recharge_id", "count"))
    )

    modelling_df = (
        subs.merge(success_agg, on="subscriber_id", how="left")
        .merge(failed_agg, on="subscriber_id", how="left")
    )

    modelling_df["n_success_6m"] = (
        pd.to_numeric(modelling_df["n_success_6m"], errors="coerce").fillna(0).astype(int)
    )
    modelling_df["n_failed_6m"] = (
        pd.to_numeric(modelling_df["n_failed_6m"], errors="coerce").fillna(0).astype(int)
    )
    modelling_df["recency_days"] = pd.to_numeric(modelling_df["recency_days"], errors="coerce")

    for col in NUMERIC_FEATURES:
        if col in modelling_df.columns:
            modelling_df[col] = pd.to_numeric(modelling_df[col], errors="coerce")

    modelling_df = normalise_missing_strings(modelling_df, CATEGORICAL_FEATURES)
    return modelling_df


def split_three_way(
    df: pd.DataFrame, feature_cols: list[str], target_col: str = "churned"
):
    """Stratified 1,440 / 480 / 480 split with subscriber_id kept on the index."""
    X = df[feature_cols].copy()
    X.index = df["subscriber_id"]

    y = pd.to_numeric(df[target_col], errors="coerce").astype(int)
    y.index = df["subscriber_id"]

    X_temp, X_test, y_temp, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_temp, y_temp, test_size=0.25, stratify=y_temp, random_state=42
    )
    return X_train, X_val, X_test, y_train, y_val, y_test


def make_preprocessor(num_cols: list[str], cat_cols: list[str]) -> ColumnTransformer:
    """Build numeric and categorical preprocessing transformers."""
    num_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    cat_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("num", num_pipe, num_cols),
            ("cat", cat_pipe, cat_cols),
        ]
    )


def evaluate_rf(
    X_tr, y_tr, X_v, y_v, num_cols: list[str], cat_cols: list[str]
) -> tuple[float, float]:
    """Fit RandomForestClassifier(n_estimators=100, random_state=42) and score validation."""
    clf = Pipeline(
        steps=[
            ("prep", make_preprocessor(num_cols, cat_cols)),
            ("model", RandomForestClassifier(n_estimators=100, random_state=42)),
        ]
    )
    clf.fit(X_tr, y_tr)
    preds = clf.predict(X_v)
    return accuracy_score(y_v, preds), f1_score(y_v, preds, pos_label=1)


def main() -> None:
    for path in (CLEAN_SUBS_PATH, CLEAN_RECH_PATH):
        if not path.exists():
            raise FileNotFoundError(f"Required input file not found: {path}")

    subs_df = pd.read_csv(CLEAN_SUBS_PATH, keep_default_na=False)
    rech_df = pd.read_csv(CLEAN_RECH_PATH, keep_default_na=False)

    mod_df = build_modelling_table(subs_df, rech_df, SNAP_DATE)
    clean_16 = NUMERIC_FEATURES + CATEGORICAL_FEATURES

    X_train, X_val, X_test, y_train, y_val, y_test = split_three_way(mod_df, clean_16)
    print(
        f"Split sizes -> Train: {len(X_train)} (churners: {int(y_train.sum())}), "
        f"Val: {len(X_val)} (churners: {int(y_val.sum())}), "
        f"Test: {len(X_test)} (churners: {int(y_test.sum())})"
    )
    print(
        f"Missing recency_days across full table: {int(mod_df['recency_days'].isna().sum())} "
        "(expected: 76)"
    )

    clean_acc, clean_f1 = evaluate_rf(
        X_train, y_train, X_val, y_val, NUMERIC_FEATURES, CATEGORICAL_FEATURES
    )

    for col in (LEAKY_NUMERIC_COL, LEAKY_CATEGORICAL_COL):
        if col not in mod_df.columns:
            raise KeyError(f"Expected leakage column '{col}' not found in modelling table.")

    leaky_num = NUMERIC_FEATURES + [LEAKY_NUMERIC_COL]
    leaky_cat = CATEGORICAL_FEATURES + [LEAKY_CATEGORICAL_COL]

    leaky_df = normalise_missing_strings(mod_df, [LEAKY_CATEGORICAL_COL])
    leaky_df[LEAKY_NUMERIC_COL] = pd.to_numeric(leaky_df[LEAKY_NUMERIC_COL], errors="coerce")

    X_tr_l, X_v_l, _, y_tr_l, y_v_l, _ = split_three_way(leaky_df, leaky_num + leaky_cat)
    leaky_acc, leaky_f1 = evaluate_rf(X_tr_l, y_tr_l, X_v_l, y_v_l, leaky_num, leaky_cat)

    print("\n--- Leakage Experiment (Validation Set, RandomForest n_estimators=100) ---")
    print(f"Clean 16 features -> Accuracy: {clean_acc:.4f} | Churn F1: {clean_f1:.4f}")
    print(f"With leaky cols   -> Accuracy: {leaky_acc:.4f} | Churn F1: {leaky_f1:.4f}")


if __name__ == "__main__":
    main()  