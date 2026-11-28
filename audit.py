from pathlib import Path
import pandas as pd


DATA_DIR = Path("data/raw")
SUBSCRIBERS_FILE = DATA_DIR / "subscribers.csv"
RECHARGES_FILE = DATA_DIR / "recharges.csv"


def is_missing_or_blank(series: pd.Series) -> pd.Series:
    """Flag NaN/null values as well as empty or whitespace-only strings."""
    nulls = series.isna()
    if series.dtype == object or pd.api.types.is_string_dtype(series):
        blanks = series.fillna("").astype(str).str.strip() == ""
        return nulls | blanks
    return nulls


def show_missing_columns(df: pd.DataFrame) -> None:
    """Print missing count and percentage for each column."""
    row_count = len(df)
    print("\nMissing / blank values per column:")
    if row_count == 0:
        print("  (empty table)")
        return

    for col in df.columns:
        count = int(is_missing_or_blank(df[col]).sum())
        pct = (count / row_count) * 100
        print(f"  {col}: {count} ({pct:.2f}%)")


def audit_subscribers(df: pd.DataFrame) -> None:
    """Run required checks and reference comparisons for subscribers.csv."""
    print("=== subscribers.csv Audit ===")
    print(f"Shape: {df.shape}")
    print("\nData types:")
    print(df.dtypes)
    show_missing_columns(df)

    exact_dupes = int(df.duplicated().sum())
    unique_subs = int(df["subscriber_id"].nunique(dropna=True))

    blank_age = int(is_missing_or_blank(df["age"]).sum())
    age_vals = pd.to_numeric(df["age"], errors="coerce")
    out_of_range_age = int(((age_vals < 10) | (age_vals > 100)).sum())

    blank_payment = int(is_missing_or_blank(df["payment_mode"]).sum())
    raw_cities = int(df["city"].nunique(dropna=False))
    raw_auto_renew = int(df["auto_renew"].nunique(dropna=False))
    blank_next_cycle = int(is_missing_or_blank(df["next_cycle_recharge_inr"]).sum())

    print("\nReference metrics (subscribers.csv):")
    print(f"  Total rows: {len(df):,} (target: 2,415)")
    print(f"  Exact duplicate rows: {exact_dupes} (target: 15)")
    print(f"  Distinct subscriber_id: {unique_subs:,} (target: 2,400)")
    print(f"  Blank age values: {blank_age} (target: 99)")
    print(f"  Age outside 10-100: {out_of_range_age} (target: 6)")
    print(f"  Blank payment_mode values: {blank_payment} (target: 116)")
    print(f"  Distinct raw city values: {raw_cities} (target: 22)")
    print(f"  Distinct raw auto_renew values: {raw_auto_renew} (target: 6)")
    print(f"  Blank next_cycle_recharge_inr: {blank_next_cycle} (target: 516)")


def audit_recharges(df: pd.DataFrame, subscribers_df: pd.DataFrame) -> None:
    """Run required checks and reference comparisons for recharges.csv."""
    print("\n=== recharges.csv Audit ===")
    print(f"Shape: {df.shape}")
    print("\nData types:")
    print(df.dtypes)
    show_missing_columns(df)

    exact_dupes = int(df.duplicated().sum())
    unique_recharges = int(df["recharge_id"].nunique(dropna=True))

    amounts = df["amount_inr"].fillna("").astype(str).str.strip()
    non_blank_amounts = amounts != ""
    numeric_amounts = pd.to_numeric(amounts, errors="coerce")
    non_plain_numbers = int((non_blank_amounts & numeric_amounts.isna()).sum())

    raw_statuses = int(df["status"].nunique(dropna=False))

    known_subscribers = set(
        subscribers_df["subscriber_id"].dropna().astype(str).str.strip()
    )
    recharge_subs = df["subscriber_id"].fillna("").astype(str).str.strip()
    orphan_recharges = int(
        ((recharge_subs != "") & (~recharge_subs.isin(known_subscribers))).sum()
    )

    print("\nReference metrics (recharges.csv):")
    print(f"  Total rows: {len(df):,} (target: 13,055)")
    print(f"  Exact duplicate rows: {exact_dupes} (target: 60)")
    print(f"  Distinct recharge_id: {unique_recharges:,} (target: 12,995)")
    print(f"  Non-plain amount_inr values: {non_plain_numbers} (target: 366)")
    print(f"  Distinct raw status values: {raw_statuses} (target: 6)")
    print(f"  Orphan subscriber_id rows: {orphan_recharges} (target: 10)")


def main() -> None:
    for path in (SUBSCRIBERS_FILE, RECHARGES_FILE):
        if not path.exists():
            raise FileNotFoundError(f"Required input file not found: {path}")

    subscribers_df = pd.read_csv(SUBSCRIBERS_FILE, keep_default_na=False)
    recharges_df = pd.read_csv(RECHARGES_FILE, keep_default_na=False)

    audit_subscribers(subscribers_df)
    audit_recharges(recharges_df, subscribers_df)


if __name__ == "__main__":
    main()