from pathlib import Path
import sqlite3
import numpy as np
import pandas as pd


SNAP_DATE = pd.Timestamp("2026-03-31")
DEFAULT_DB_PATH = Path("data/tataplay.db")
DEFAULT_CLEAN_SUBS_PATH = Path("data/clean/subscribers.csv")
DEFAULT_CLEAN_RECH_PATH = Path("data/clean/recharges.csv")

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

MODEL_FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES


def compute_recharge_features(
    recharges_df: pd.DataFrame, snap_date: pd.Timestamp = SNAP_DATE
) -> pd.DataFrame:
    """Compute per-subscriber n_success_6m, n_failed_6m, and recency_days as of snap_date."""
    rech = recharges_df.copy()
    rech["subscriber_id"] = rech["subscriber_id"].astype(str).str.strip()
    rech["status_norm"] = rech["status"].astype(str).str.strip().str.lower()
    rech["recharge_date_ts"] = pd.to_datetime(rech["recharge_date"], errors="coerce")

    success_rows = rech[rech["status_norm"] == "success"]
    success_agg = (
        success_rows.groupby("subscriber_id", as_index=False)
        .agg(
            n_success_6m=("recharge_id", "count"),
            last_success_date=("recharge_date_ts", "max"),
        )
    )
    success_agg["recency_days"] = (snap_date - success_agg["last_success_date"]).dt.days
    success_agg = success_agg[["subscriber_id", "n_success_6m", "recency_days"]]

    failed_rows = rech[rech["status_norm"] == "failed"]
    failed_agg = (
        failed_rows.groupby("subscriber_id", as_index=False)
        .agg(n_failed_6m=("recharge_id", "count"))
    )

    combined = success_agg.merge(failed_agg, on="subscriber_id", how="outer")
    combined["n_success_6m"] = (
        pd.to_numeric(combined["n_success_6m"], errors="coerce").fillna(0).astype(int)
    )
    combined["n_failed_6m"] = (
        pd.to_numeric(combined["n_failed_6m"], errors="coerce").fillna(0).astype(int)
    )
    combined["recency_days"] = pd.to_numeric(combined["recency_days"], errors="coerce")
    return combined


def build_modelling_table(
    subs_df: pd.DataFrame,
    recharges_df: pd.DataFrame,
    snap_date: pd.Timestamp = SNAP_DATE,
) -> pd.DataFrame:
    """Build modelling table with 16 clean features as of snap_date."""
    subs = subs_df.copy()
    subs["subscriber_id"] = subs["subscriber_id"].astype(str).str.strip()

    rech_feats = compute_recharge_features(recharges_df, snap_date=snap_date)
    merged = subs.merge(rech_feats, on="subscriber_id", how="left")

    merged["n_success_6m"] = (
        pd.to_numeric(merged["n_success_6m"], errors="coerce").fillna(0).astype(int)
    )
    merged["n_failed_6m"] = (
        pd.to_numeric(merged["n_failed_6m"], errors="coerce").fillna(0).astype(int)
    )
    merged["recency_days"] = pd.to_numeric(merged["recency_days"], errors="coerce")

    for col in NUMERIC_FEATURES:
        if col in merged.columns:
            merged[col] = pd.to_numeric(merged[col], errors="coerce")

    return merged


def query_sql_subscriber_summary(
    subscriber_id: str, db_path: Path = DEFAULT_DB_PATH
) -> dict[str, int]:
    """Query tenure_months and failed recharge count (NULL sums treated as 0) from SQLite."""
    sid = str(subscriber_id).strip()
    with sqlite3.connect(db_path) as conn:
        sub_row = conn.execute(
            "SELECT tenure_months FROM subscribers WHERE subscriber_id = ?",
            (sid,),
        ).fetchone()
        rech_row = conn.execute(
            """
            SELECT COALESCE(SUM(CASE WHEN LOWER(TRIM(status)) = 'failed' THEN 1 ELSE 0 END), 0)
            FROM recharges
            WHERE subscriber_id = ?
            """,
            (sid,),
        ).fetchone()

    tenure_val = 0 if (sub_row is None or sub_row[0] is None) else int(sub_row[0])
    failed_val = 0 if (rech_row is None or rech_row[0] is None) else int(rech_row[0])
    return {
        "tenure_months": tenure_val,
        "n_failed_6m": failed_val,
    }


def build_feature_row_for_subscriber(
    subscriber_id: str,
    subs_df: pd.DataFrame,
    recharges_df: pd.DataFrame,
    db_path: Path = DEFAULT_DB_PATH,
    snap_date: pd.Timestamp = SNAP_DATE,
) -> tuple[pd.DataFrame, int, int]:
    """Build single-row feature DataFrame for subscriber_id with NaNs properly set."""
    sid = str(subscriber_id).strip()
    mod_table = build_modelling_table(subs_df, recharges_df, snap_date=snap_date)
    row_df = mod_table[mod_table["subscriber_id"] == sid].copy()
    if row_df.empty:
        raise KeyError(f"Subscriber {sid} not found in subscribers table.")

    sql_summary = query_sql_subscriber_summary(sid, db_path=db_path)
    tenure_int = int(sql_summary["tenure_months"])
    failed_int = int(sql_summary["n_failed_6m"])

    row_df["tenure_months"] = tenure_int
    row_df["n_failed_6m"] = failed_int

    X_row = row_df[MODEL_FEATURES].copy()
    X_row.index = pd.Index([sid], name="subscriber_id")
    X_row = X_row.replace({None: np.nan, "": np.nan})

    for col in NUMERIC_FEATURES:
        X_row[col] = pd.to_numeric(X_row[col], errors="coerce")

    return X_row, tenure_int, failed_int