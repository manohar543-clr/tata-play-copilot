from pathlib import Path
import pandas as pd


RAW_SUBSCRIBERS_PATH = Path("data/raw/subscribers.csv")
CLEAN_DIR = Path("data/clean")
CLEAN_SUBSCRIBERS_PATH = CLEAN_DIR / "subscribers_clean.csv"

CITY_MAP = {
    "bangalore": "Bengaluru",
    "bengaluru": "Bengaluru",
    "bombay": "Mumbai",
    "mumbai": "Mumbai",
    "madras": "Chennai",
    "chennai": "Chennai",
    "calcutta": "Kolkata",
    "kolkata": "Kolkata",
    "new delhi": "Delhi",
    "delhi": "Delhi",
    "hyd": "Hyderabad",
    "hyderabad": "Hyderabad",
    "pune": "Pune",
}

AUTO_RENEW_MAP = {
    "yes": "Yes",
    "y": "Yes",
    "no": "No",
    "n": "No",
}


def blanks_to_na(series: pd.Series) -> pd.Series:
    """Replace empty or whitespace-only strings with pd.NA."""
    as_text = series.astype("string")
    is_blank = as_text.isna() | (as_text.str.strip() == "")
    return as_text.mask(is_blank, pd.NA)


def clean_subscribers(df: pd.DataFrame) -> pd.DataFrame:
    """Clean subscribers data in order without imputing missing values."""
    # 1. Drop exact duplicate rows while preserving order
    subs = df.drop_duplicates().copy()

    # Normalize blank strings to pd.NA on object/string columns
    for col in subs.select_dtypes(include=["object", "string"]).columns:
        subs[col] = blanks_to_na(subs[col])

    # 2. Standardise city to the 7 canonical cities
    city_key = subs["city"].str.strip().str.lower()
    subs["city"] = city_key.map(CITY_MAP).fillna(subs["city"])

    # 3. Standardise auto_renew to "Yes" / "No"
    renew_key = subs["auto_renew"].str.strip().str.lower()
    subs["auto_renew"] = renew_key.map(AUTO_RENEW_MAP).fillna(subs["auto_renew"])

    # 4. Invalidate age values outside 10-100 without imputing missing values
    age_num = pd.to_numeric(subs["age"], errors="coerce").astype("Float64")
    invalid_age = (age_num < 10) | (age_num > 100)
    subs["age"] = age_num.mask(invalid_age, pd.NA)

    # Keep next_cycle_recharge_inr numeric without filling missing values
    if "next_cycle_recharge_inr" in subs.columns:
        subs["next_cycle_recharge_inr"] = pd.to_numeric(
            subs["next_cycle_recharge_inr"], errors="coerce"
        ).astype("Float64")

    return subs


def report_summary(subs: pd.DataFrame) -> None:
    """Print summary counts against reference metrics."""
    total = len(subs)
    print(f"Cleaned rows: {total:,} (expected: 2,400)")

    print("\nCity counts:")
    print(subs["city"].value_counts(dropna=False))

    print("\nauto_renew counts:")
    print(subs["auto_renew"].value_counts(dropna=False))

    print(f"\nMissing age: {int(subs['age'].isna().sum())} (expected: 104)")
    print(f"Missing payment_mode: {int(subs['payment_mode'].isna().sum())} (expected: 114)")

    if "churned" in subs.columns:
        churned = int((pd.to_numeric(subs["churned"], errors="coerce") == 1).sum())
        pct = (churned / total) * 100 if total else 0.0
        print(f"Churned subscribers: {churned} ({pct:.2f}%, expected: 514 / 21.42%)")


def main() -> None:
    if not RAW_SUBSCRIBERS_PATH.exists():
        raise FileNotFoundError(f"Required input file not found: {RAW_SUBSCRIBERS_PATH}")

    raw_subs = pd.read_csv(RAW_SUBSCRIBERS_PATH, keep_default_na=False)
    cleaned_subs = clean_subscribers(raw_subs)

    report_summary(cleaned_subs)

    CLEAN_DIR.mkdir(parents=True, exist_ok=True)
    cleaned_subs.to_csv(CLEAN_SUBSCRIBERS_PATH, index=False)
    print(f"\nSaved cleaned subscribers to: {CLEAN_SUBSCRIBERS_PATH}")


if __name__ == "__main__":
    main()