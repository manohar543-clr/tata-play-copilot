from pathlib import Path
import sqlite3
import pandas as pd


CLEAN_DIR = Path("data/clean")
DB_PATH = Path("data/tataplay.db")
QUERIES_PATH = Path("sql/queries.sql")

SUBS_CSV = CLEAN_DIR / "subscribers.csv"
RECH_CSV = CLEAN_DIR / "recharges.csv"
PLANS_CSV = CLEAN_DIR / "plans.csv"


def load_database(
    clean_subs: pd.DataFrame,
    clean_rech: pd.DataFrame,
    plans: pd.DataFrame,
    db_path: Path = DB_PATH,
) -> None:
    """Load cleaned tables into SQLite with ISO YYYY-MM-DD recharge_date strings."""
    db_path.parent.mkdir(parents=True, exist_ok=True)

    rech_for_db = clean_rech.copy()
    if "recharge_date" in rech_for_db.columns:
        rech_for_db["recharge_date"] = (
            pd.to_datetime(rech_for_db["recharge_date"], errors="raise")
            .dt.strftime("%Y-%m-%d")
        )

    conn = sqlite3.connect(db_path)
    try:
        clean_subs.to_sql("subscribers", conn, if_exists="replace", index=False)
        rech_for_db.to_sql("recharges", conn, if_exists="replace", index=False)
        plans.to_sql("plans", conn, if_exists="replace", index=False)
        conn.commit()
    finally:
        conn.close()


def split_sql_statements(sql_text: str) -> list[str]:
    """Split SQL script into individual statements while stripping full-line comments."""
    cleaned_lines = [
        line for line in sql_text.splitlines() if not line.strip().startswith("--")
    ]
    joined = "\n".join(cleaned_lines)
    return [stmt.strip() for stmt in joined.split(";") if stmt.strip()]


def verify_q1_in_pandas(
    clean_subs: pd.DataFrame, clean_rech: pd.DataFrame, plans: pd.DataFrame
) -> None:
    """Verify Q1 Premium row metrics directly in pandas."""
    success_rech = clean_rech[
        clean_rech["status"].astype(str).str.strip().str.lower() == "success"
    ].copy()
    success_rech["amount_inr"] = pd.to_numeric(success_rech["amount_inr"], errors="coerce")

    merged = (
        success_rech.merge(clean_subs, on="subscriber_id", how="inner")
        .merge(plans, on="plan_id", how="inner")
    )
    grouped = (
        merged.groupby("plan_name", as_index=False)
        .agg(
            total_revenue_inr=("amount_inr", "sum"),
            avg_recharge_inr=("amount_inr", "mean"),
            distinct_subscribers=("subscriber_id", "nunique"),
        )
        .sort_values("total_revenue_inr", ascending=False)
    )

    premium = grouped[grouped["plan_name"] == "Premium"].iloc[0]
    assert int(round(premium["total_revenue_inr"])) == 1471199
    assert round(float(premium["avg_recharge_inr"]), 2) == 860.35
    assert int(premium["distinct_subscribers"]) == 339
    print("\n[Pandas Q1 Check Passed] Premium -> sum: 1,471,199 | mean: 860.35 | nunique: 339")


def main() -> None:
    for path in (SUBS_CSV, RECH_CSV, PLANS_CSV, QUERIES_PATH):
        if not path.exists():
            raise FileNotFoundError(f"Required file not found: {path}")

    clean_subs = pd.read_csv(SUBS_CSV, keep_default_na=False)
    clean_rech = pd.read_csv(RECH_CSV, keep_default_na=False)
    plans = pd.read_csv(PLANS_CSV, keep_default_na=False)

    load_database(clean_subs, clean_rech, plans, DB_PATH)
    verify_q1_in_pandas(clean_subs, clean_rech, plans)

    statements = split_sql_statements(QUERIES_PATH.read_text(encoding="utf-8"))
    conn = sqlite3.connect(DB_PATH)
    try:
        for idx, sql in enumerate(statements, start=1):
            df_out = pd.read_sql_query(sql, conn)
            print(f"\n=== Q{idx} ({len(df_out)} rows) ===")
            if idx == 2:
                zero_tenure = int(
                    (pd.to_numeric(df_out["tenure_months"], errors="coerce") == 0).sum()
                )
                print(f"Total never-recharged subscribers: {len(df_out)} (tenure_months == 0: {zero_tenure})")
                print(df_out[["subscriber_id", "city", "tenure_months", "churned"]].head(10).to_string(index=False))
            elif idx == 3:
                rank1_by_city = (
                    df_out[df_out["spend_rank"] == 1]
                    .groupby("city")["subscriber_id"]
                    .count()
                )
                print("RANK() == 1 counts by city:")
                print(rank1_by_city.to_string())
                print("\nKolkata first 4 rows:")
                print(
                    df_out[df_out["city"] == "Kolkata"]
                    .head(4)[["subscriber_id", "total_spent", "spend_rank", "dense_spend_rank", "row_num_rank"]]
                    .to_string(index=False)
                )
            else:
                print(df_out.to_string(index=False))
    finally:
        conn.close()


if __name__ == "__main__":
    main()
    