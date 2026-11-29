from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from collinearity_and_spend import ALPHA_GRID, CLEAN_SUBS_PATH, SPEND_FEATURES


TEST_SCORES_PATH = Path("outputs/test_scores.csv")
SEGMENTS_PATH = Path("outputs/segments.csv")
OUTPUTS_DIR = Path("outputs")
PRIORITY_OUT_PATH = OUTPUTS_DIR / "retention_priority.csv"

OUTPUT_COLUMNS = [
    "subscriber_id",
    "churn_probability",
    "predicted_next_recharge_inr",
    "revenue_at_risk_inr",
    "segment_name",
    "churned",
]


def fit_best_ridge_spend_model(subs_df: pd.DataFrame) -> Pipeline:
    """Fit 5-fold CV tuned Ridge spend pipeline on retained subscribers (churned == 0)."""
    numeric_cols = sorted(set(SPEND_FEATURES + ["next_cycle_recharge_inr", "churned"]))
    df = subs_df.copy()
    for col in numeric_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    retained = df[(df["churned"] == 0) & (df["next_cycle_recharge_inr"].notna())].copy()
    X_spend = retained[SPEND_FEATURES]
    y_spend = retained["next_cycle_recharge_inr"]

    X_train, _, y_train, _ = train_test_split(
        X_spend, y_spend, test_size=0.2, random_state=42
    )

    ridge_pipe = Pipeline([
        ("scaler", StandardScaler()),
        ("ridge", Ridge()),
    ])
    search = GridSearchCV(
        estimator=ridge_pipe,
        param_grid={"ridge__alpha": ALPHA_GRID},
        scoring="r2",
        cv=5,
        n_jobs=-1,
    )
    search.fit(X_train, y_train)
    return search.best_estimator_


def main() -> None:
    for path in (TEST_SCORES_PATH, CLEAN_SUBS_PATH, SEGMENTS_PATH):
        if not path.exists():
            raise FileNotFoundError(f"Required input file not found: {path}")

    scores_df = pd.read_csv(TEST_SCORES_PATH, keep_default_na=False)
    subs_df = pd.read_csv(CLEAN_SUBS_PATH, keep_default_na=False)
    seg_df = pd.read_csv(SEGMENTS_PATH, keep_default_na=False)

    assert len(scores_df) == 480, f"Expected 480 test_scores rows, got {len(scores_df)}"

    scores_df["subscriber_id"] = scores_df["subscriber_id"].astype(str).str.strip()
    subs_df["subscriber_id"] = subs_df["subscriber_id"].astype(str).str.strip()
    seg_df["subscriber_id"] = seg_df["subscriber_id"].astype(str).str.strip()

    for col in SPEND_FEATURES:
        subs_df[col] = pd.to_numeric(subs_df[col], errors="coerce")

    # Join 7 spend features and segment_name onto the 480 test subscribers
    spend_subset = subs_df[["subscriber_id"] + SPEND_FEATURES].drop_duplicates("subscriber_id")
    seg_subset = seg_df[["subscriber_id", "segment_name"]].drop_duplicates("subscriber_id")

    merged = (
        scores_df.merge(spend_subset, on="subscriber_id", how="left")
        .merge(seg_subset, on="subscriber_id", how="left")
    )
    assert len(merged) == 480, f"Row count changed after join: {len(merged)}"
    assert not merged[SPEND_FEATURES].isna().any().any(), "Missing spend features after join"

    best_ridge = fit_best_ridge_spend_model(subs_df)

    merged["churn_probability"] = pd.to_numeric(merged["churn_probability"], errors="coerce")
    merged["churned"] = pd.to_numeric(merged["churned"], errors="coerce").astype(int)
    merged["predicted_next_recharge_inr"] = best_ridge.predict(merged[SPEND_FEATURES])
    merged["revenue_at_risk_inr"] = (
        merged["churn_probability"] * merged["predicted_next_recharge_inr"]
    )

    top15 = (
        merged.sort_values("revenue_at_risk_inr", ascending=False)
        .head(15)[OUTPUT_COLUMNS]
        .copy()
    )

    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    top15.to_csv(PRIORITY_OUT_PATH, index=False)

    total_rev_at_risk = float(top15["revenue_at_risk_inr"].sum())
    actual_churners_top15 = int(top15["churned"].sum())
    base_churn_rate_pct = float(scores_df["churned"].astype(float).mean()) * 100.0

    print("=== Top 15 Retention Priority Subscribers ===")
    print(top15.to_string(index=False))
    print("\n=== Summary ===")
    print(f"  Sum of revenue_at_risk_inr (Top 15): INR {total_rev_at_risk:,.2f}")
    print(
        f"  Actual churners in Top 15: {actual_churners_top15} of 15 "
        f"(min bar: 9 of 15 | test base rate: {base_churn_rate_pct:.1f}%)"
    )
    print(f"  Saved top 15 priority list to: {PRIORITY_OUT_PATH}")


if __name__ == "__main__":
    main()